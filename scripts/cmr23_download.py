"""Fetch CMRxRecon 2023 via short-lived authorized links and keep Cine only."""
import concurrent.futures as cf
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import secrets
import shutil
import subprocess
import tarfile
import time
from urllib.parse import urlsplit
import requests

CHUNK=1024*1024
BASE=Path.home()/'casl'
CTL=BASE/'jobs/data-prep/cmr23-control'
OUT=BASE/'datasets/CMRxRecon2023'
PARTS=OUT/'.parts'


def publish(path, data):
    tmp=path.with_name(path.name+'.writing')
    tmp.write_text(data)
    tmp.replace(path)


def obtain(names):
    nonce=secrets.token_hex(8)
    cert=CTL/'cert.pem'
    key=CTL/'key.pem'
    dest=CTL/(nonce+'.cms')
    publish(CTL/'request',nonce+'\n'+' '.join(names)+'\n'+cert.read_text())
    print('REQUEST',len(names),names[0],flush=True)
    for _ in range(360):
        if dest.is_file():
            try:
                p=subprocess.run(['openssl','cms','-decrypt','-binary','-inform','DER','-in',str(dest),
                                  '-recip',str(cert),'-inkey',str(key)],capture_output=True,check=True)
                result=json.loads(gzip.decompress(p.stdout))
                if sorted(result)!=sorted(names):
                    raise ValueError('unexpected files')
                return result
            finally:
                dest.unlink(missing_ok=True)
                publish(CTL/'request','WAIT')
        time.sleep(5)
    raise TimeoutError('waiting for local authorization')


def md5(path):
    h=hashlib.md5(usedforsecurity=False)
    with path.open('rb') as f:
        for data in iter(lambda:f.read(4*CHUNK),b''):
            h.update(data)
    return h.hexdigest()


def fetch(name,meta):
    size,tag,url=meta
    u=urlsplit(url)
    if (u.scheme!='https' or not u.hostname.endswith('.amazonaws.com') or u.username or u.password
        or not 0<size<32*1024**3 or not re.fullmatch('[a-f0-9]{32}',tag)):
        raise ValueError('bad metadata')
    path=PARTS/name
    if path.is_symlink():
        raise ValueError('unsafe target')
    with requests.Session() as s:
        s.trust_env=False
        for attempt in range(6):
            start=path.stat().st_size if path.exists() else 0
            if start>size:
                raise ValueError('oversized part')
            if start==size:
                break
            try:
                headers={'Accept-Encoding':'identity'}
                if start:
                    headers['Range']='bytes=%d-'%start
                with s.get(url,headers=headers,stream=True,allow_redirects=False,timeout=(18,90)) as response:
                    code=response.status_code
                    if code in (401,403):
                        print('REFRESH',name,code,flush=True)
                        return False
                    if code not in (200,206):
                        print('HTTP',name,code,flush=True)
                        time.sleep(6)
                        continue
                    if code==206:
                        if response.headers.get('Content-Range')!='bytes %d-%d/%d'%(start,size-1,size):
                            raise ValueError('wrong range')
                    elif start:
                        raise ValueError('no range support')
                    if int(response.headers.get('Content-Length',size-start))!=size-start:
                        raise ValueError('wrong length')
                    now=time.monotonic()
                    with path.open('ab' if start else 'xb') as stream:
                        for block in response.iter_content(CHUNK):
                            if stream.tell()+len(block)>size:
                                raise ValueError('overflow')
                            stream.write(block)
                            if time.monotonic()-now>180:
                                print('BYTES',name,stream.tell(),size,flush=True)
                                now=time.monotonic()
                if path.stat().st_size==size:
                    break
            except requests.RequestException as e:
                print('RETRY',name,type(e).__name__,flush=True)
                time.sleep(3+attempt)
        if not path.is_file() or path.stat().st_size!=size:
            return False
    if md5(path)!=tag:
        raise ValueError('MD5 mismatch '+name)
    print('VERIFIED',name,size,flush=True)
    return True


class Joined:
    def __init__(self, paths):
        self.paths=iter(paths)
        self.f=None

    def read(self,n):
        chunks=[]
        while n:
            if self.f is None:
                path=next(self.paths,None)
                if path is None:
                    break
                self.f=path.open('rb')
            block=self.f.read(n)
            if not block:
                self.close()
                continue
            chunks.append(block)
            n-=len(block)
        return b''.join(chunks)

    def close(self):
        if self.f:
            self.f.close()
            self.f=None


def extract(dest,parts,metadata):
    stage=dest.with_name('.'+dest.name+'.working')
    if stage.is_symlink() or dest.exists():
        raise ValueError('unsafe staging area')
    stage.mkdir(exist_ok=True)
    stream=Joined(parts)
    seen={}
    try:
        with gzip.GzipFile(fileobj=stream,mode='rb') as raw:
            with tarfile.open(fileobj=raw,mode='r|',bufsize=CHUNK) as tar:
                for entry in tar:
                    rel=PurePosixPath(entry.name)
                    if not entry.isfile() or not any('cine' in s.lower() for s in rel.parts):
                        continue
                    if rel.is_absolute() or '..' in rel.parts or '\\' in str(rel):
                        raise ValueError('unsafe member')
                    path=stage/str(rel)
                    if str(rel) in seen or stage.resolve() not in path.resolve().parents or path.is_symlink():
                        raise ValueError('unsafe member')
                    path.parent.mkdir(parents=True,exist_ok=True)
                    h=hashlib.sha256()
                    with tar.extractfile(entry) as f, path.open('wb') as g:
                        for block in iter(lambda:f.read(CHUNK),b''):
                            h.update(block)
                            g.write(block)
                    if path.stat().st_size!=entry.size:
                        raise ValueError('wrong output size')
                    seen[str(rel)]=[entry.size,h.hexdigest()]
            while raw.read(CHUNK):
                pass
    finally:
        stream.close()
    if not any(n.lower().endswith('.mat') for n in seen):
        raise ValueError('no Cine MAT files; retain parts')
    publish(stage/'verified.json',json.dumps(dict(parts=metadata,files=seen),indent=1))
    stage.rename(dest)
    print('EXTRACTED',dest.name,len(seen),sum(v[0] for v in seen.values()),flush=True)
    for part in parts:
        if part.is_file() and not part.is_symlink() and part.stat().st_size==metadata[part.name][0]:
            part.unlink()


def run():
    os.umask(0o077)
    if not os.environ.get('SLURM_JOB_ID') or not str(BASE.resolve()).startswith('/seu_share/'):
        raise RuntimeError('SEU SHARE Slurm only')
    for path in (CTL,OUT,PARTS):
        if path.resolve()!=path:
            raise ValueError('symlink')
        path.mkdir(exist_ok=True,parents=True)
    with Path(__file__).with_name('cmr23_files.csv').open() as f:
        names=[row['name'] for row in csv.DictReader(f)]
    key=CTL/'key.pem'
    cert=CTL/'cert.pem'
    publish(CTL/'request','WAIT')
    subprocess.run(['openssl','req','-x509','-newkey','rsa:3072','-nodes','-days','2',
                    '-subj','/CN=SEU-CMR23-Transfer','-keyout',str(key),'-out',str(cert)],
                    check=True,stderr=subprocess.DEVNULL)
    success=False
    try:
        for group,count in [('TrainingSet',17),('ValidationSet',8),('TestSet',13)]:
            parts=[group+'.tar.gz-part-%02d'%i for i in range(count)]
            if not set(parts).issubset(names):
                raise ValueError('bad manifest')
            dest=OUT/group
            if (dest/'verified.json').is_file():
                continue
            pending=parts.copy()
            meta={}
            for attempt in range(6):
                urls=obtain(pending)
                failed=[]
                with cf.ThreadPoolExecutor(len(pending)) as pool:
                    jobs={pool.submit(fetch,name,urls[name]):name for name in pending}
                    for result in cf.as_completed(jobs):
                        name=jobs[result]
                        if result.result():
                            meta[name]=urls[name][:2]
                        else:
                            failed.append(name)
                del urls
                if not failed:
                    break
                pending=failed
            if set(meta)!=set(parts):
                raise RuntimeError('transfer incomplete')
            extract(dest,[PARTS/p for p in parts],meta)
        success=True
        print('CMR23_CINE_OK')
    finally:
        publish(CTL/'request','DONE' if success else 'STOP')
        key.unlink(missing_ok=True)
        cert.unlink(missing_ok=True)


if __name__=='__main__':
    run()
