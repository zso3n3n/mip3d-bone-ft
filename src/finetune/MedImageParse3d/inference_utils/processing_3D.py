import numpy as np
import cv2

def combine_pixels(imgs, macro=False):
    """Combine 4 images into a single image. 
    The pixels of the images are arranged in a 2x2 grid.
    Args:
        imgs (np.ndarray): shape (4, h, w)
    """
    assert len(imgs) == 4
    h, w = imgs[0].shape
    out = np.zeros((h*2, w*2), dtype=imgs[0].dtype)
    if not macro:
        out[::2, ::2] = imgs[0]
        out[::2, 1::2] = imgs[1]
        out[1::2, ::2] = imgs[2]
        out[1::2, 1::2] = imgs[3]
    else:
        out[:h, :w] = imgs[0]
        out[:h, w:] = imgs[1]
        out[h:, :w] = imgs[2]
        out[h:, w:] = imgs[3]
    return out

def split_pixels(img, macro=False):
    """Split a single image into 4 images. 
    The pixels of the images are arranged in a 2x2 grid.
    Args:
        img (np.ndarray): shape (h*2, w*2)
    """
    h, w = img.shape
    assert h % 2 == 0 and w % 2 == 0
    out = np.zeros((4, h//2, w//2), dtype=img.dtype)
    if not macro:
        out[0] = img[::2, ::2]
        out[1] = img[::2, 1::2]
        out[2] = img[1::2, ::2]
        out[3] = img[1::2, 1::2]
    else:
        out[0] = img[:h//2, :w//2]
        out[1] = img[:h//2, w//2:]
        out[2] = img[h//2:, :w//2]
        out[3] = img[h//2:, w//2:]
    return out


def fractal_encoding(imgs, order, macro=False):
    """Encode a sequence of images into a single one using fractal encoding.
    Args:
        imgs (list): list of images to encode. Can not be empty.
        order (int): number of iterations to encode
    """
    h, w = imgs[0].shape
    if order == 0:
        return imgs[0]
    else:
        imgs_to_encode = []
        for i in range(3):
            lowres_img = cv2.resize(imgs[min(i, len(imgs)-1)], (w//2, h//2))
            imgs_to_encode.append(lowres_img)
        next_order = fractal_encoding(imgs[min(3, len(imgs)-1):], order-1, macro=macro)
        next_order = cv2.resize(next_order, (w//2, h//2))
        return combine_pixels(imgs_to_encode + [next_order], macro=macro)
    
def fractal_decoding(img, order, macro=False):
    """Decode a fractal encoded image.
    Args:
        img (np.ndarray): fractal encoded image
        order (int): number of iterations to decode
        
    Returns:
        list of images decoded from the fractal encoded image
    """
    h, w = img.shape
    if order == 0:
        return [img]
    else:
        imgs = split_pixels(img, macro=macro)
        decoded_imgs = [cv2.resize(imgs[i], (w, h)) for i in range(3)]
        next_order = fractal_decoding(imgs[3], order-1, macro=macro)
        next_order = [cv2.resize(_, (w, h)) for _ in next_order]
        return decoded_imgs + next_order
        
        
def encode_3D_to_RGB(imgs, slice_id, order, macro=False):
    """Encode a 3D volume into a RGB image.
    Args:
        imgs (list): list of processed images to encode in the order of slices
        slice_id (int): slice id to encode
        order (int): number of iterations to encode
    """
    assert 0 <= slice_id < len(imgs)
    h, w = imgs[slice_id].shape
    rgb = np.zeros((h, w, 3), dtype=np.uint16)
    
    # Red channel
    rgb[..., 0] = imgs[slice_id]
    
    # Green channel
    slices = imgs[slice_id+1:]
    if len(slices) == 0:
        slices = [imgs[slice_id]]
    rgb[..., 1] = fractal_encoding(slices, order, macro=macro)
    
    # Blue channel
    slices = imgs[:slice_id][::-1]
    if len(slices) == 0:
        slices = [imgs[slice_id]]
    rgb[..., 2] = fractal_encoding(slices, order, macro=macro)
    
    return rgb
    
    
    
def combine_slices(slices, extra=None):
    """combine slices into 16 bit image with 3 channels.
    Each slice contains 12 bit integer values. We use the first 12 bits of each channel.
    The extra slice is used to fill the last 4 bits of each channel. The 12 bits in the extra slice
    is split into 3 channels of 4 bits each.
    Args:
        slices (list): list of 3 slices to combine
        extra: extra slice to add to the image
    """
    if extra is None:
        extra = np.zeros_like(slices[0])
    img = np.zeros((*slices[0].shape, 3), dtype=np.uint16)
    img[..., 0] = slices[0] << 4
    img[..., 1] = slices[1] << 4
    img[..., 2] = slices[2] << 4
    extra = split_bits(extra, in_bits=12, out_bits=4)
    img[..., 0] |= extra[0]
    img[..., 1] |= extra[1]
    img[..., 2] |= extra[2]
    return img

def extract_slice(img, extra_bits=4):
    """Extract the exact slice from the 3D image.
    The extracted slice is from the last 4 bits of each channel."""
    n_channels = img.shape[-1]
    extra = img % (2**extra_bits)
    return combine_bits(np.split(extra, n_channels, axis=-1), 
                        in_bits=extra_bits, out_bits=n_channels*extra_bits)[..., 0]


def split_bits(x, in_bits=12, out_bits=4):
    """split bits of x into out_bits channels.
    Args:
        x : input item
        in_bits (int): number of bits in input item
        out_bits (int): number of bits in output item
    """
    assert in_bits % out_bits == 0
    n_channels = in_bits // out_bits
    mask = 2**out_bits - 1
    return [(x >> (i * out_bits)) & mask for i in range(n_channels)]

def combine_bits(x, in_bits=4, out_bits=12):
    """combine bits of x into a single channel.
    Args:
        x (np.ndarray or list): input items
        in_bits (int): number of bits in input items
        out_bits (int): number of bits in output items
    """
    assert out_bits % in_bits == 0
    n_channels = out_bits // in_bits
    mask = 2**in_bits - 1
    return sum([(x[i] & mask) << (i * in_bits) for i in range(n_channels)])
