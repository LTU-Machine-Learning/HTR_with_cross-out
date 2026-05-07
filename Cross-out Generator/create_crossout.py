import cv2
from threading import Thread 
from contextlib import contextmanager
import sys, os
import glob
from skimage import img_as_ubyte
import skimage.io as img_io

from src.generator import StrikeThroughGenerator, StrikeThroughType

def GenerateStrike(type, src_path, dst_path):
    image = cv2.imread(str(src_path), cv2.CV_8UC1)
    generator = StrikeThroughGenerator()
    output, strike_type = generator.generate_struck_word(image, StrikeThroughType(type))
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    img_io.imsave(dst_path, img_as_ubyte(output))

def makeStikeforAllTypes(strike_types, src_dir, dst_dir, img_name):
    threads = {}
    for strike_type, strike_id in strike_types.items():
        src_img_path = f"{src_dir}/{img_name}"
        dst_img_path = f"{dst_dir}/{strike_type}/{img_name}"
        if not os.path.exists(dst_img_path):
            threads[f"thread{strike_id}"] = Thread(target=GenerateStrike, args=(strike_id, src_img_path, dst_img_path))

    # Start all threads
    for thread in threads.values():
        thread.start()

    # Optionally join threads if you want to wait for all threads to finish
    for thread in threads.values():
        thread.join()

def verifyFile(strike_types, src_dir, dst_dir, img_name):
    file_error = 0
    for strike_type, strike_id in strike_types.items():
        dst_img_path = f"{dst_dir}/{strike_type}/{img_name}"
        if not os.path.exists(dst_img_path):
            file_error += 1
            makeStikeforAllTypes(strike_types, src_dir, dst_dir, img_name)

    if file_error > 0 :
        verifyFile(strike_types, src_dir, dst_dir, img_name)

def get_file_names(file_root, ext):
    file_files = glob.glob(os.path.join(file_root, f"*.{ext}"))
    file_names = [os.path.splitext(os.path.basename(f))[0] for f in file_files]
    return file_names

root_dir = "Sample_DATASET"
split = "test"
src_dir = f"{root_dir}/source"
dst_dir = f"{root_dir}/destination"

strike_types = {"SINGLE_LINE":0, "DOUBLE_LINE":1, "DIAGONAL":2, "CROSS":3, "WAVE":4, "ZIG_ZAG":5, "SCRATCH":6 }


image_ids = get_file_names(src_dir, "png")
for image_id in image_ids:
    print(f"{image_id}")
    makeStikeforAllTypes(strike_types, src_dir, dst_dir, f"{image_id}.png")
    verifyFile(strike_types, src_dir, dst_dir, f"{image_id}.png")
