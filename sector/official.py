"""All transmissions. Run the published Open-H-RF operator sequence and retain
its linear output before frame-wise normalization. No learned processing.
"""
import json
from importlib.metadata import version
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import yaml
from .common import BASE, ROOT, Fan, complete, display, film, finish, record, u8


URL = "https://github.com/open-h/Open-H-RF/blob/main/datasets/"


def spec(task):
    """Parameters transcribed from Open-H-RF. Only 'ray' is an ablation."""
    if task not in ("zea-tech", "zea-fund", "zea-harm", "zea-ray"):
        raise ValueError(task)
    tech, harm, ray = (task == "zea-"+s for s in ("tech", "harm", "ray"))
    if tech:
        src = "technion/cardiac/pipeline.yaml"
        params = dict(f_number=0, selected_transmits="all", n_ch=2,
                      enable_scanline=True, grid_type="polar",
                      polar_limits=[-0.6545, 0.6545], zlims=[0., 0.0872], grid_size_z=680)
        ops = [dict(name="keras.ops.cast", params=dict(dtype="float32"))]
        label = None
    else:
        src = "tue-cardiac/pipelines/pipeline" + ("_harmonic" if harm else "") + ".yaml"
        params = dict(selected_transmits="all", pixels_per_wavelength=4 if harm else 2,
                      f_number=0.6, apply_lens_correction=True, lens_thickness=0.001,
                      lens_sound_speed=1000, bandwidth=2.e6, dynamic_range=[-60, 0],
                      grid_type="polar", polar_limits=[-0.785398, 0.785398],
                      zlims=[0., 0.11354112])
        if ray:
            params["enable_scanline"] = True
        ops = [dict(name="cast", params=dict(dtype="float32")), "band_pass_filter",
               "apply_window", "demodulate", dict(name="downsample", params=dict(factor=2))]
        label = "focused_harm" if harm else "focused_fund"
    bf = dict(beamformer="delay_and_sum")
    bf["enable_aligned_apodization" if tech or ray else "enable_pfield"] = True
    ops.extend([dict(name="beamform", params=bf), "envelope_detect",
                "normalize", "log_compress", "scan_convert"])
    if tech:
        ops = [dict(name=x) if isinstance(x, str) else x for x in ops]
    return dict(parameters=params, pipeline=dict(operations=ops)), URL+src, label


def grid_axes(xyz):
    """Validate the actual grid before using its polar coordinates."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 3 or xyz.shape[2] != 3 or not np.isfinite(xyz).all():
        raise ValueError(xyz.shape)
    x, y, z = np.moveaxis(xyz, -1, 0)
    a = np.arctan2(x[-1], z[-1])
    r = np.median(np.hypot(x,z), axis=1)
    err = max(np.max(np.abs(x-r[:,None]*np.sin(a))),
              np.max(np.abs(z-r[:,None]*np.cos(a))), np.max(np.abs(y)))
    if err > 2.e-5:
        raise ValueError(("not a sector at the origin", err))
    return r,a,float(err)


def single(outputs, pipeline):
    x = np.asarray(outputs[pipeline.output_key])
    if x.shape[0] != 1:
        raise ValueError(x.shape)
    x = x[0].squeeze()
    if x.ndim != 2:
        raise ValueError(x.shape)
    return x


def make_config(out, task):
    from zea import Config, Pipeline
    values, url, label = spec(task)
    path = out/"pipeline.yaml"
    path.write_text(yaml.safe_dump(values, sort_keys=False))
    cfg = Config.from_path(str(path))
    full = Pipeline.from_config(cfg)
    values["pipeline"]["operations"] = values["pipeline"]["operations"][:-3]
    path = out/"envelope.yaml"
    path.write_text(yaml.safe_dump(values, sort_keys=False))
    prefix = Pipeline.from_config(Config.from_path(str(path)))
    return cfg, full, prefix, url, label


def process_clip(out,task,row,settings):
    import zea
    cfg,full,prefix,url,label = settings
    tech = label is None
    key = row["key"]
    dest = out/key
    dest.mkdir(exist_ok=True)
    if complete(dest):
        return json.loads((dest/"done.json").read_text())["frames"]
    start = time.monotonic()
    anchor = 8 if key == "c1" else 0
    path = BASE/("Technion" if tech else "TUe")/(key+".hdf5")
    with zea.File(str(path)) as handle:
        track = handle if tech else handle.tracks[list(handle.track_labels).index(label)]
        data = track.data.raw_data
        n = data.shape[0]
        if n <= anchor or (label != "focused_harm" and n != row["frames"]):
            raise ValueError((key, n, row["frames"]))
        print("INPUT", key, label, data.shape, flush=True)
        params = track.load_parameters(**cfg.parameters)
        xyz = np.asarray(params.grid)
        np.save(dest/"grid_m.npy",xyz)
        r,a,grid_error = grid_axes(xyz)
        fan = Fan(a,r)
        extent = np.asarray(params.extent_imshow)
        print("GRID", key, fan.shape, "error_m", grid_error, flush=True)
        # Reproduce the original script on the anchor, including normalization
        # and scan conversion. Keep this separate from the locked-window cine.
        inputs = full.prepare_parameters(params)
        image = single(full(**{full.key:data[anchor:anchor+1]}, **inputs),full)
        np.save(dest/"official_db.npy",image)
        keep = np.isfinite(image)
        if not keep.any() or np.std(image[keep]) < 1.e-5:
            raise ValueError("invalid official anchor")
        x = np.nan_to_num(image,nan=-60,neginf=-60,posinf=0)
        view = Image.fromarray(u8(1+x/60))
        ratio = abs(float((extent[1]-extent[0])/(extent[2]-extent[3])))
        view.resize((round(view.height*ratio),view.height),
                    Image.Resampling.BILINEAR).save(dest/"official.png")
        print("ANCHOR",key,anchor,image.shape,"range",float(x.min()),float(x.max()),flush=True)
        del inputs
        prep = prefix.prepare_parameters(params)
        p = dest/"linear.npy"
        shape = (n,*fan.shape)
        resume = dest/"progress.json"
        done = 0
        if p.exists() and resume.exists():
            done = json.loads(resume.read_text())["done"]
        buf = np.lib.format.open_memmap(p, mode="r+" if done else "w+", dtype="f",shape=shape)
        if buf.shape != shape or not 0 <= done <= n:
            raise ValueError("unexpected resume shape")
        for i in range(done,n):
            amp = single(prefix(**{prefix.key:data[i:i+1]}, **prep),prefix)
            if (amp.shape != fan.shape or not np.isfinite(amp).all() or
                    amp.min()<0 or amp.max()<=0):
                raise ValueError((key, i, amp.shape, np.nanmin(amp),np.nanmax(amp)))
            buf[i] = amp
            if (i+1)%10 == 0 or i+1==n or not i:
                buf.flush()
                record(resume,dict(done=i+1))
                print("FRAME",key,i+1,n,round(time.monotonic()-start,2),flush=True)
    # Determine one white level per cine. Process one image at a time even
    # for the finer harmonic grid. There is no temporal filtering.
    ref = float(np.median([np.percentile(b,99.9) for b in buf]))
    if not np.isfinite(ref) or ref<=0:
        raise ValueError("empty cine")
    class Level:
        def __init__(self,db):
            self.db=db
        def __len__(self):
            return n
        def __getitem__(self,i):
            return display(buf[i],ref,self.db)
    film(dest/"locked.mp4",[(str(db)+" dB / locked",Level(db),fan)
                            for db in (40,50,60,70)],20 if tech else 33,anchor)
    Image.fromarray(u8(fan(Level(60)[anchor]))).save(dest/"sector.png")
    Image.fromarray(u8(display(buf[:,:,len(a)//2].T,ref))).save(dest/"M.png")
    frames = [float(Level(60)[i].mean()) for i in range(n)]
    np.savez(dest/"coords.npz",r=r,angles=a)
    meta = dict(task=task,key=key,frames=n,anchor=anchor,source=url,track=label,
                native_grid=list(fan.shape),extent_m=extent.tolist(),grid_error_m=grid_error,
                pitch_m=fan.pitch,white=ref,source_sha256_m28=row["sha256"],
                protocol="single-ray ablation" if task=="zea-ray" else "published",
                frame_mean=frames,largest_mean_jump=float(np.abs(np.diff(frames)).max()),
                display_fps=20 if tech else 33,fps_source="preview",
                elapsed_s=time.monotonic()-start)
    finish(dest,meta)
    print("OK",key,n,round(meta["elapsed_s"],2),flush=True)
    return n


def run(task,out):
    import jax
    import zea
    zea.init_device()
    if jax.default_backend()!="gpu":
        raise RuntimeError(str(jax.devices()))
    versions = {pkg:version(pkg) for pkg in ("zea","keras","jax","numpy","h5py")}
    print("ENV",versions, jax.devices(), flush=True)
    record(out/"environment.json",dict(versions=versions,devices=str(jax.devices()),
                                        job=os.getenv("SLURM_JOB_ID")))
    settings = make_config(out,task)
    tech = task=="zea-tech"
    rows = json.loads((ROOT/"jobs/meas28"/("techpack" if tech else "tuepack")/"index.json").read_text())
    keys = ["c1","a1"] if tech else ["subject-012","subject-001","subject-002"]
    rows.sort(key=lambda v:keys.index(v["key"]) if v["key"] in keys else 10)
    count = sum(process_clip(out,task,row,settings) for row in rows)
    if len(rows)!=(25 if tech else 12) or (task!="zea-harm" and count!=(777 if tech else 1200)):
        raise ValueError("unexpected coverage")
    record(out/"ok.json",dict(task=task,frames=count,clips=len(rows)))


if __name__ == "__main__":
    run(sys.argv[1],Path(sys.argv[2]))
