import numpy as np
import os
join = os.path.join 
from skimage import io, transform
from tqdm import tqdm
import nibabel as nib
import torch
from .processing_3D import encode_3D_to_RGB


def inference_3D(model, image_data, prompt, modality, bs=16, image_size=512, fractal_order=0):
    """
    Inference on 3D image
    Args:
        model (torch model): trained model
        image_data (np.array): 3D image data with shape (x, y, z)
        prompt (str): text prompt for the model
        modality (str): modality of the image
        z_axis (int): axis for z dimension
        bs (int): batch size for inference
        image_size (int): size for image inference
    """
    # preprocess image
    image = process_image(image_data, modality, image_size=image_size)
    # get device from model
    device = next(model.parameters()).device
    # infer image in batches
    n_slices = image.shape[0]
    masks = []
    with torch.no_grad():
        for i in tqdm(range(0, n_slices, bs)):
            batch = []
            for j in range(i, min(i+bs, n_slices)):
                rgb = encode_3D_to_RGB(image, j, order=fractal_order, macro=False)
                batch.append(rgb)
            batch = np.stack(batch).astype(np.float32) / 256.0
            batch = torch.from_numpy(batch).permute(0,3,1,2).float().to(device)
            data = {"image": batch, "text": [prompt]*batch.size(0)}
            predictions = model(data, mode="eval")

            pred_mask = predictions['predictions']["pred_gmasks"].cpu().numpy()
            object_existence = predictions['predictions']["object_existence"].cpu().numpy()

            for j in range(pred_mask.shape[0]):
                if object_existence[j] > 0.0:
                    # interpolate mask to original size
                    mask = pred_mask[j,0]
                    # bilinear interpolation
                    mask = transform.resize(mask, (image_size, image_size), order=1, mode='constant', 
                                            preserve_range=True, anti_aliasing=True)
                    # threshold mask
                    mask = (mask > 0.0).astype(np.uint8)
                else:
                    mask = np.zeros((image_size, image_size), dtype=np.uint8)
                masks.append(mask)

    original_mask = process_mask(np.stack(masks), image_data.shape, image_size=image_size)
    return original_mask
                    

def process_image(image_data, modality, image_size=512):
    """
    Preprocess nifti image data
    Args:
        image_data (np.array): 3D image data with shape (x, y, z)
        modality (str): modality of the image
        z_axis (int): axis for z dimension
        image_size (int): size of the output image
    Returns:
        resized_image (np.array): preprocessed 3D image data with shape (z, image_size, image_size)"""
    
    # nii preprocess start
    if modality == "CT":
        lower_bound = -1024
        upper_bound = 1024
        image_data_pre = np.clip(image_data, lower_bound, upper_bound)
        image_data_pre = (
            (image_data_pre - np.min(image_data_pre))
            / (upper_bound - lower_bound)
            * 65535.0
        )
    else:
        lower_bound, upper_bound = 0, np.percentile(image_data[image_data > 0], 99.9)
        image_data_pre = np.clip(image_data, lower_bound, upper_bound)
        image_data_pre = (
            (image_data_pre - np.min(image_data_pre))
            / (upper_bound - lower_bound)
            * 65535.0
        )

    shape = image_data_pre.shape
    
    # pad to square with equal padding on both sides
    if shape[0] > shape[1]:
        pad = (shape[0]-shape[1])//2
        pad_width = ((0,0), (pad, pad), (0,0))
    elif shape[0] < shape[1]:
        pad = (shape[1]-shape[0])//2
        pad_width = ((pad, pad), (0,0), (0,0))
    else:
        pad_width = None
    
    if pad_width is not None:
        image_data_pre = np.pad(image_data_pre, pad_width, 'constant', constant_values=0)

    # resize to 512x512
    resized_image = np.zeros((shape[2], image_size, image_size), dtype=np.float32)
    for ii in range(shape[2]):
        resized_image[ii,:,:] = transform.resize(image_data_pre[:,:,ii], (image_size, image_size), order=3, 
                                                 mode='constant', preserve_range=True, anti_aliasing=True)

    return resized_image


def process_mask(pred_mask, ori_size, image_size=512):
    """
    Postprocess predicted mask
    Args:
        pred_mask (np.array): predicted mask with shape (z, image_size, image_size)
        ori_size (tuple): original size of the image
        image_size (int): size of the output image
    Returns:
        resized_mask (np.array): postprocessed mask with shape (ori_size[0], ori_size[1], z)
    """
    padded_size = max(ori_size)
    resized_mask = np.zeros((padded_size, padded_size, pred_mask.shape[0]), dtype=np.uint8)
    for ii in range(pred_mask.shape[0]):
        resized_mask[:,:,ii] = transform.resize(pred_mask[ii,:,:], (padded_size, padded_size), order=0, 
                                                mode='constant', preserve_range=True, anti_aliasing=False)
    # cut out equal padding
    if ori_size[0] > ori_size[1]:
        pad = (padded_size-ori_size[1])//2
        resized_mask = resized_mask[:,pad:pad+ori_size[1],:]
    elif ori_size[0] < ori_size[1]:
        pad = (padded_size-ori_size[0])//2
        resized_mask = resized_mask[pad:pad+ori_size[0],:,:]
    else:
        pass

    return resized_mask
