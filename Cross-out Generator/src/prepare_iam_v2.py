#Source: https://github.com/georgeretsi/HTR-best-practices/blob/main/prepare_iam.py

import os 
import sys
from tqdm import tqdm
import numpy as np
import xml.etree.ElementTree as ET
from PIL import Image
import cv2
import shutil

yolo_classes = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ' ', '!', '"', '#', '&', "'", '(', ')', '*', '+', ',', '-', '.', '/', ':', ';', '?']

# main function - read the xml files and prepare the data
def prepare_iam_data(iam_dataset_path, output_path, pad_size=16, scale=1.0):
    
    #form_path = f"{iam_dataset_path}/forms"
    words_path = f"{iam_dataset_path}/words"
    xmls_path = f"{iam_dataset_path}/xml"
    splits_path = f"{iam_dataset_path}/splits"   


    # check if output directory exists
    
    os.makedirs(output_path, exist_ok=True)

    # check for train / val / test subdirectories
    os.makedirs(os.path.join(output_path, "train", "images"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "val", "images"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "test", "images"), exist_ok=True)

    os.makedirs(os.path.join(output_path, "train", "labels"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "val", "labels"), exist_ok=True)
    os.makedirs(os.path.join(output_path, "test", "labels"), exist_ok=True)

    # check if form directory exists
    #if not os.path.exists(form_path):
    #    print("Form directory does not exist")
    #    return None
    
    # check if words directory exists
    if not os.path.exists(words_path):
        print("Words directory does not exist")
        return None

    # check if xml directory exists
    if not os.path.exists(xmls_path):
        print("XML directory does not exist")
        return None

    # check if splits directory exists
    if not os.path.exists(splits_path):
        print("Splits directory does not exist")
        return None
    
    # get the list of xml files
    xml_files = os.listdir(xmls_path)


    # splitting the train/test set based on https://github.com/georgeretsi/HTR-best-practices/tree/main 
    train_set = np.loadtxt(os.path.join(splits_path, 'train.uttlist'), dtype=str)
    val_set = np.loadtxt(os.path.join(splits_path, 'validation.uttlist'), dtype=str)
    test_set = np.loadtxt(os.path.join(splits_path, 'test.uttlist'), dtype=str)

    gt_lines = {'train': [], 'val': [], 'test': []}
    # iterate over the xml files
    for xml_file in tqdm(xml_files):

        # get the file name
        file_name = xml_file.split(".")[0]

        if file_name in train_set:
            subset = "train"
        elif file_name in val_set:
            subset = "val"
        elif file_name in test_set:
            subset = "test"
        else:
            continue

            
        # get the xml file
        xml_file = os.path.join(xmls_path, xml_file)

        # use xml parser to read the xml file
        xml_tree = ET.parse(xml_file)
        #h, w = form_img.shape
        
        # find the <handwritten-part> tag
        handwritten_part = xml_tree.find("handwritten-part")

        # find tags starting with <line ...>
        lines = handwritten_part.findall("line")

        # for each line tag find id, text and bounding box
        for line in lines:
            
            # skip the lines with segementation errors
            segmentation_status = line.get("segmentation")
            if segmentation_status == "err":
                continue
            
            words = line.findall("word")
            
            for word in words:               
                id = word.get("id")
                text = word.get("text")
                
                # skip the words with labelled as # 
                if text == "#":
                    continue
                
                # copy the word image from the words folder
                #trying to get the folder structure ...
                folder_parts = id.split('-')
                folder_path = folder_parts[0] + '/' + folder_parts[0] + '-' + folder_parts[1]

                #actual image path
                word_image = os.path.join(words_path, folder_path, f"{id}.png")
                
                try:
                    destination_file = os.path.join(output_path, subset, "images", f"{id}.png")
                    shutil.copyfile(word_image, destination_file)

                    # get the bounding box
                    yolo_annotations = get_yolo_annotation(text, yolo_classes)
                    yolo_annotation_path = os.path.join(output_path, subset, "labels", id + ".txt")
                    
                    with open(yolo_annotation_path, "w") as f:
                        f.writelines(yolo_annotations)

                except Exception as e:
                    print(f"Error processing word {id}: {e}")
                
                #break            
        #break

    return None

def str_pixel_width_calculator(string_in):
    char_widths = [0] * len(string_in)

    for ii in range(len(string_in)):
        letter_width = 0

        char = string_in[ii]
        #print(char)
        if char in ['.', ',', "'"]:
            letter_width = 8
        elif char in ["0","1","2","3","4","5","6","7","8","9"]:
            letter_width = 15
        elif char in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'K', 'L', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'X', 'Y', 'Z']:
            letter_width = 23
        elif char in ['I', 'J', '-']:
            letter_width = 15 
        elif char == 'M':
            letter_width = 26 
        elif char == 'W':
            letter_width = 39
        elif char in ['a', 'b', 'c', 'd', 'e', 'g', 'h', 'k', 'n', 'o', 'p', 'q', 's', 'u', 'v', 'x', 'y', 'z']:
            letter_width = 15  
        elif char in ['i', 'l']:
            letter_width = 8 
        elif char in ['r', 't', 'j', 'f']:
            letter_width = 12 
        elif char in ['m', 'w']:
            letter_width = 24 
        elif char in [';', '!', '?', '(', ')', '"', ":", "&", "#", "*", " ", '/', "+"]:
            letter_width = 15

        char_widths[ii] = letter_width

    char_widths = [width / sum(char_widths) for width in char_widths]  # normalize lengths
    return char_widths

def add_width_buffer(char_widths):
    buffer_char_widths = char_widths[:]
    for width in range(len(char_widths)):
        if width == 0 and width == len(char_widths):
            buffer_char_widths[width] = 1 #To fix single letters
        elif width == 0 or width == len(char_widths):
            buffer_char_widths[width] = char_widths[width] * 1.05 
        else:
            buffer_char_widths[width] = char_widths[width] * 1.1
    return buffer_char_widths

def get_yolo_annotation(text, yolo_classes):    
    annotations = []

    char_widths = str_pixel_width_calculator(text)    
    
    char_widths_with_buffer = add_width_buffer(char_widths)
    char_positions = [0] + [sum(char_widths[:j]) for j in range(1, len(char_widths))]
            
    for j, char in enumerate(text):
        char_width = char_widths[j]
        x_center = char_positions[j] + (char_width / 2) if j < len(text) - 1 else 1 - (char_widths_with_buffer[j] / 2)
        y_center = 0.5  # Assuming center alignment vertically
        
        box_width = char_widths_with_buffer[j]
        if box_width > 1.0:
            box_width = 1.0

        box_height = 1.0  # Assuming the character spans the full height of the image
        class_label = yolo_classes.index(char)

        annotations.append(f"{class_label} {x_center} {y_center} {box_width} {box_height}\n")
                    
    return annotations

# main call - arguments are the paths to the form and xml directories
if __name__ == '__main__':

    iam_dataset_path = "Cross-Out/Dataset/IAM"    
    output_path = "Cross-Out/Dataset/IAM/out3"

    # prepare the data
    prepare_iam_data(iam_dataset_path, output_path, pad_size=2, scale=0.5)





