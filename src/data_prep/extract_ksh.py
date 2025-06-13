#!/usr/bin/env python3
import argparse, json, pathlib, zipfile
import nibabel as nib, numpy as np, shutil

JOINTS = {
    "knee":    ["femur_left","femur_right","tibia_left","tibia_right","patella_left","patella_right"],
    "shoulder":["humerus_left","humerus_right","scapula_left","scapula_right","clavicle_left","clavicle_right"],
    "hip":     ["femur_left","femur_right","pelvis"],
}

def main(zip_path, out_dir):
    out = pathlib.Path(out_dir); out.mkdir(exist_ok=True)
    # unpack
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall("/tmp/totalseg")
    # load LUT
    lut_f = pathlib.Path("/tmp/totalseg")/"labels_bones.json"
    lut = {v["name"]:int(k) for k,v in json.load(open(lut_f)).items()}
    # iterate cases
    for case in pathlib.Path("/tmp/totalseg").glob("*/images.nii.gz"):
        segf = case.parent/"segmentations.nii.gz"
        arr  = nib.load(segf).get_fdata()
        for joint,names in JOINTS.items():
            ids = [lut[n] for n in names]
            if not np.isin(arr, ids).any(): continue
            dst = out/joint; dst.mkdir(parents=True, exist_ok=True)
            # save image + binary mask
            subj = case.parent.name
            img_dst = dst/f"{subj}_image.nii.gz"
            msk_dst = dst/f"{subj}_mask.nii.gz"
            nib.save(nib.load(case), img_dst)
            mask = (np.isin(arr, ids)).astype("uint8")
            nib.save(nib.Nifti1Image(mask, nib.load(case).affine), msk_dst)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--zip",       type=pathlib.Path, required=True)
    p.add_argument("--out_dir",   type=pathlib.Path, required=True)
    args=p.parse_args()
    main(args.zip, args.out_dir)
