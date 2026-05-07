import os
import sys
#sys.path.insert(0, os.getcwd())
#sys.path.append("IAM Strikethrough Database")

import shutil
from pathlib import Path
import glob
import random
import cv2
import csv
from tqdm import tqdm

from generator import StrikeThroughGenerator, StrikeThroughType
import concurrent.futures  
from threading import Thread 

#https://theautomatic.net/2021/11/27/how-to-stop-long-running-code-in-python/
import stopit
from stopit import threading_timeoutable as timeoutable


#https://stackoverflow.com/questions/11130156/suppress-stdout-stderr-print-from-python-functions
from contextlib import contextmanager
import sys, os

@contextmanager
def suppress_stdout():
    with open(os.devnull, "w") as devnull:
        old_stdout = sys.stdout
        sys.stdout = devnull
        try:  
            yield
        finally:
            sys.stdout = old_stdout
######################################


def get_image_files(directory_path):
    image_files = []
    image_ids=[]
    for root, _, files in os.walk(directory_path):
        for filename in files:
            if filename.endswith('.png'):
                image_files.append(os.path.join(root, filename))
                image_ids.append(filename)
    return image_ids, image_files


def crossout_images(source_path, destination_path, type_id=-1):
    image_ids, image_files = get_image_files(source_path + "/images")
         
    existing_images = glob.glob(destination_path + "/images/*.png")
    existing_images = [os.path.basename(x) for x in existing_images]

    error_file = Path(destination_path) / 'errors.txt'
    #with open(error_file, 'r') as f:
    #    errors = f.readlines()
    #    errors = [x.split(" - ")[0] for x in errors]

    struck_data = [['image_id', 'strike_type']]

    images_path = source_path + '/images'    

    os.makedirs(destination_path + "/images", exist_ok=True)
    os.makedirs(destination_path + "/labels", exist_ok=True)
    
    struck_csv = Path(destination_path) / 'struck.csv'
    
    for image_id in tqdm(image_ids):      
        
        #check if the image already exists in the destination folder               
        if image_id in existing_images:
            continue
        
        #if image_id in errors:
        #    continue

        #print(image_id)        

        try:
            idx = image_ids.index(image_id)           
            #print(image_files[idx])
            
            #copy the image from the IAM dataset
            #shutil.copy2(image_files[idx], destination_path)

            #print("Copied {}".format(image_files[idx]))           
            
            strikethrough_type_pool = list(range(0, 7)) * int(len(image_ids) / 7)
            random.shuffle(strikethrough_type_pool)

            generator = StrikeThroughGenerator()

            #for struck, strikethrough_type_id in zip(image_files, strikethrough_type_pool):
            img_source = Path(image_files[idx]) #get_source_path(original_path, struck)
            
            if type_id != -1:
                strikethrough_type_id = type_id
            else:
                strikethrough_type_id = strikethrough_type_pool[idx]
            
            original = cv2.imread(str(img_source), cv2.CV_8UC1)

            
            #with suppress_stdout():   
            #    with stopit.ThreadingTimeout(2, swallow_exc=False) as context_manager:
            output, strike_type = generator.generate_struck_word(original, StrikeThroughType(strikethrough_type_id))

            #if context_manager.state == context_manager.TIMED_OUT:
                #print("Timeout out {0}".format(img_source.name))

            #    with open(error_file, 'a') as f:
            #        f.write("{0} - {1}\n".format(img_source.name, "Timeout"))

            #    continue
            
            #output, strike_type = generator.generate_struck_word(original, StrikeThroughType(strikethrough_type_id))

            os.makedirs(str(Path(destination_path) / "images"), exist_ok=True)                
            cv2.imwrite(str(Path(destination_path) / "images" /  img_source.name), output)

            shutil.copy2(Path(source_path) / "labels" / img_source.name.replace("png","txt"), Path(destination_path) / "labels" / img_source.name.replace("png","txt"))

            #struck_data.append([image_ids[idx], strike_type.name])   
        
            #print("Copied {0}".format(image_id))

        except Exception as error:
                #print("Skipped {0} due to an error. {1}".format(img_source.name, error)) 
                
                with open(error_file, 'a') as f:
                    f.write("{0} - {1}\n".format(img_source.name, error))
                #raise                        
        #break

        # Did code finish running in under 5 seconds?
        #if context_manager.state == context_manager.EXECUTED:
        #    print("COMPLETE...")
         
        # Did code timeout?
        #elif context_manager.state == context_manager.TIMED_OUT:
        #    print("DID NOT FINISH...")

    #with open(struck_csv, 'w') as outfile:
    #    writer = csv.writer(outfile)
    #    writer.writerows(struck_data)


def process_strikethrough_type(strikethrough_type, dataset_path, destination_path):
        strikethrough_type_id = strikethrough_type.value
        strikethrough_type_name = strikethrough_type.name

        os.makedirs(f'{destination_path}/IAM-{strikethrough_type_name}', exist_ok=True)

        shutil.copyfile(f"{dataset_path}/data.yaml", f'{destination_path}/IAM-{strikethrough_type_name}/data.yaml')

        source = f"{dataset_path}/train"
        dst = f"{destination_path}/IAM-{strikethrough_type_name}/train/"
        #crossout_images(source, dst, strikethrough_type_id)                         
        #return
        thread1 = Thread(target=crossout_images, args=(source, dst, strikethrough_type_id))

        source = f"{dataset_path}/test"
        dst = f"{destination_path}/IAM-{strikethrough_type_name}/test/"
        #crossout_images(source, dst, strikethrough_type_id)
        thread2 = Thread(target=crossout_images, args=(source, dst, strikethrough_type_id))

        source = f"{dataset_path}/val"
        dst = f"{destination_path}/IAM-{strikethrough_type_name}/val/"
        #crossout_images(source, dst, strikethrough_type_id)
        thread3 = Thread(target=crossout_images, args=(source, dst, strikethrough_type_id))

        thread1.start()
        thread2.start()
        thread3.start()

        thread1.join()     
        thread2.join()
        thread3.join()   

if __name__ == '__main__':

    dataset_path = "Cross-Out/Dataset/IAM/out3"
    destination_path = "Cross-Out/Dataset/IAM-CROSSED-OUT-V2"

    #with concurrent.futures.ThreadPoolExecutor() as executor:
    #    executor.map(process_strikethrough_type, StrikeThroughType)

    process_strikethrough_type(StrikeThroughType.SINGLE_LINE, dataset_path, destination_path)

    #process_strikethrough_type(StrikeThroughType.DOUBLE_LINE)

    #process_strikethrough_type(StrikeThroughType.WAVE)

    #process_strikethrough_type(StrikeThroughType.ZIG_ZAG)

    #process_strikethrough_type(StrikeThroughType.CROSS)

    #process_strikethrough_type(StrikeThroughType.DIAGONAL)

    #process_strikethrough_type(StrikeThroughType.SCRATCH)


    
