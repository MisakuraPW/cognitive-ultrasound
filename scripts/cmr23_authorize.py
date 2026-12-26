"""Interactive local Synapse authorization. Only encrypted temporary S3 links go to SEU."""
import base64, csv, gzip, json, re, subprocess, sys, time
from pathlib import Path
from urllib.parse import urlsplit
import requests
from cryptography import x509
from cryptography.hazmat.primitives.serialization import pkcs7, Encoding

HERE = Path(__file__).resolve().parent
BASE = 'https://repo-prod.prod.sagebase.org'
ROOT = 'cd "$HOME/casl/jobs/data-prep/cmr23-control" && '
CLIENT = HERE / 'seu_portal' / 'client.cjs'


def send(cmd):
    p = subprocess.run(['node', str(CLIENT), 'exec', '--timeout', '25', '--stdin'],
                       input=cmd.encode(), capture_output=True, timeout=150)
    if p.returncode:
        raise RuntimeError('SEU link unavailable')
    return p.stdout.decode().strip()


def links(token, rows):
    files = [dict(fileHandleId=h, associateObjectId=e, associateObjectType='FileEntity')
             for name,e,h in rows]
    res = requests.post(BASE+'/file/v1/fileHandle/batch', timeout=25, allow_redirects=False,
                        headers={'Authorization':'Bearer '+token},
                        json={'requestedFiles':files,'includePreSignedURLs':True,
                              'includeFileHandles':True,'includePreviewPreSignedURLs':False})
    if res.status_code not in (200,201):
        raise RuntimeError('Synapse HTTP '+str(res.status_code))
    entries = res.json()['requestedFiles']
    by_id = {str(x.get('fileHandleId') or (x.get('fileHandle') or {}).get('id')):x for x in entries}
    out = {}
    for name,e,h in rows:
        x = by_id[h]
        if x.get('failureCode'):
            raise RuntimeError(e+' '+str(x['failureCode'])[:48])
        meta = x['fileHandle']
        url = x['preSignedURL']
        u = urlsplit(url)
        if (u.scheme != 'https' or not u.hostname.endswith('.amazonaws.com')
                or u.username or u.password or u.port not in (None,443)):
            raise RuntimeError('unexpected origin')
        if str(meta['id']) != h or meta['fileName'] != name:
            raise RuntimeError('file mismatch')
        out[name] = [int(meta['contentSize']),meta['contentMd5'].lower(),url]
    return out


def envelope(cert, items):
    doc = gzip.compress(json.dumps(items).encode())
    data = (pkcs7.PKCS7EnvelopeBuilder().set_data(doc).add_recipient(cert)
            .encrypt(Encoding.DER,[pkcs7.PKCS7Options.Binary]))
    return base64.b64encode(data).decode()


def ask():
    import tkinter as tk
    from tkinter.simpledialog import askstring
    window=tk.Tk()
    window.withdraw()
    window.attributes('-topmost',True)
    token=askstring('Synapse · CMRxRecon 2023 → SEU SHARE',
                    '仅在本机向 Synapse 申请本次下载的临时链接。\n'
                    '请粘贴仅有 View 和 Download 权限的临时 Personal Access Token。\n'
                    '请勿输入账户密码。令牌仅在本进程内存中使用。',show='*',parent=window)
    window.destroy()
    return (token or '').strip()


def main():
    with (HERE/'cmr23_files.csv').open() as f:
        rows=list(csv.reader(f))[1:]
    token=ask()
    if not token:
        print("CANCELLED")
        return
    first = links(token, [next(r for r in rows if r[1]=='syn53162168')])
    print('AUTH_OK',list(first.values())[0][:2],flush=True)
    del first
    last = ''
    end = time.monotonic()+86400
    while time.monotonic()<end:
        try:
            result=send(ROOT+'if test -f request; then cat request; else echo WAIT; fi')
            if result.startswith('DONE') or result.startswith('STOP'):
                print(result[:30],flush=True)
                return
            if result != 'WAIT' and result != last:
                nonce, names, pem = result.split('\n',2)
                if not re.fullmatch('[a-f0-9]{16}',nonce):
                    raise RuntimeError('bad request')
                chosen=[row for row in rows if row[0] in names.split()]
                if not chosen or len(chosen)!=len(names.split()):
                    raise RuntimeError('unexpected files')
                cert=x509.load_pem_x509_certificate(pem.encode())
                items=links(token,chosen)
                data=envelope(cert,items)
                if len(data)>31000:
                    raise RuntimeError('envelope too large')
                cmd=(ROOT+f"umask 077 && test \"$(head -1 request)\" = {nonce} && "
                     f"printf '%s' '{data}' | base64 -d > {nonce}.tmp && mv {nonce}.tmp {nonce}.cms && echo SENT")
                if send(cmd)=='SENT':
                    print('SENT',len(items),sum(v[0] for v in items.values()),flush=True)
                    last=result
            time.sleep(30 if last else 6)
        except (requests.RequestException,subprocess.TimeoutExpired):
            print('NETWORK_RETRY',flush=True)
            time.sleep(25)
        except RuntimeError as err:
            print(str(err)[:64],flush=True)
            if 'SEU link unavailable' not in str(err):
                return
            time.sleep(25)


if __name__=='__main__':
    try:
        main()
    except Exception as e:
        print('AUTH_ERROR',type(e).__name__,str(e)[:60] if type(e) in (RuntimeError,KeyError) else '',flush=True)
        sys.exit(1)
