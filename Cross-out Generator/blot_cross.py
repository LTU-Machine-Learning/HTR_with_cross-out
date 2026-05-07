import numpy as np
import sys
import os
from skimage import img_as_ubyte
import skimage.io as img_io
from hwb import HandWrittenBlot
import cv2
import shutil

base_dir = "../DATASETS/IAM/"
split = "test"  #For each split, the script need to run separately (tain, val, test)

src_dir = base_dir + "processed_words/" + split
dst_dir = f"{base_dir}striked_v3/{split}/images/BLOT_3"

def myBlot1(img):
    image0 = cv2.imread(img)
    image = cv2.cvtColor(image0, cv2.COLOR_BGR2RGB)
    (iy, ix, _) = image.shape
    magine = 10

    indice_up, indice_dn = calculate_blot_area(image0)

    min_y = (indice_up//4)*3 if indice_up > 0 else indice_up

    rect_config = {
        'x': (magine, ix-magine),
        'y': (magine, iy-magine),
        'h': (magine, iy-magine),
        'w': (magine, ix-magine),
    }
    
    blot_params = {
        'incline': (-10, 10),
        'intensivity': (0.2, 0.3),
        'transparency': (0.05, 0.3),
        'count': (1, 10),
    }
        
    blots = HandWrittenBlot(rect_config, blot_params)
    if (ix > 20) and (iy>20):
        new_img = blots(image) 
    else:
        new_img = image
    return new_img

#Blot V2 | Blot the most dense area

def calculate_blot_area(image0):
    image2 = cv2.cvtColor(image0, cv2.COLOR_RGB2GRAY)
    image2 = 1 - image2
    row_sum = np.sum(image2, axis=1)

    mean = np.mean(row_sum)

    indice_up = np.where(row_sum >= mean)[0][0]
    indice_dn = np.where(row_sum >= mean)[0][-1]

    return int(indice_up), int(indice_dn)

def myBlot2(img):
    image0 = cv2.imread(img)
    image = cv2.cvtColor(image0, cv2.COLOR_BGR2RGB)
    (iy, ix, _) = image.shape
    magine = 10

    indice_up, indice_dn = calculate_blot_area(image0)

    min_y = (indice_up//4)*3 if indice_up > 0 else indice_up

    rect_config = {
        'x': (magine, ix-magine),
        'y': (min_y, indice_dn),
        'h': ((indice_dn-indice_up)//2, (indice_dn-indice_up)),
        'w': (magine, ix-magine),
    }

    count1 = 1 if ix//35 < 1 else ix//35
    count2 = 2 if ix//35 < 1 else ix//35
    
    blot_params = {
        'incline': (0, 0), #-10, 10
        'intensivity': (0.3, 0.3), #0.2, 0.3
        'transparency': (0.2, 0.2), #(0.05, 0.3)
        'count': (count1, count2), #1, 10
    }
    #print(ix//35)
    blots = HandWrittenBlot(rect_config, blot_params)
    
    if (ix > 20) and (iy>20):
        new_img = blots(image) 
    else:
        new_img = image
    return new_img

error_files = ["r06-022-03-05.png", "a01-117-05-02.png"]

# filename = "a01-038-03-03.png"
# src_img = f"{src_dir}/{filename}"
# dst_image = myBlot2(src_img)
# img_io.imsave(f"{dst_dir}/{filename}", img_as_ubyte(dst_image))
# print(np.sum(dst_image))
# print(dst_image)


###########################################################################################
# the myBlot1 generates cross-outs everyware
# the myBlot2 generates the coss-outs in most dense area
# Update myBlot1 or myBlot2 in bellow code accordingly
###########################################################################################
with open(os.path.join(src_dir, 'gt.txt'), 'r') as f:
    for line in f:
        img_id, transcr = line.strip().split(' ')[0], ' '.join(line.strip().split(' ')[1:])
        filename = img_id + ".png"
        if filename not in error_files:
            #print(filename)
            src_img = f"{src_dir}/{filename}"
            dst_image = myBlot2(src_img)
            
            if np.sum(dst_image) < 20000 :
                dst_image = myBlot2(src_img)

            if np.sum(dst_image) < 20000 :
                dst_image = myBlot2(src_img)        

            if np.sum(dst_image) < 20000 :
                print(f"Direct file copy: {filename}")
                shutil.copy(src_img, f"{dst_dir}/{filename}")
            else:
                os.makedirs(dst_dir, exist_ok=True)
                img_io.imsave(f"{dst_dir}/{filename}", img_as_ubyte(dst_image))