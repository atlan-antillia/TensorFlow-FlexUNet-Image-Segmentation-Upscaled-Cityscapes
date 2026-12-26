# Copyright 2026 antillia.com Toshiyuki Arai
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# 2026/12/26
# Resizer.py

import os
import sys
import shutil
import h5py

import cv2
import numpy as np
from PIL import Image
import glob
import numpy as np

import traceback

class Resizer:

  def __init__(self, ratio=3):
    self.resize_ratio = ratio
     
  def generate(self, ratio, images_dir, masks_dir, output_images_dir, output_masks_dir):
    self.output_images_dir = output_images_dir
    self.output_masks_dir  = output_masks_dir

    image_files = sorted(glob.glob(images_dir + "/*.png"))
    mask_files  = sorted(glob.glob(masks_dir  + "/*.png"))
    num = len(image_files)
    index = 10000
    for i in range(num):
      index += 1
      image = cv2.imread(image_files[i])
      mask  = cv2.imread(mask_files[i])
      h, w  = image.shape[:2]
      # Moddifie the mask color order to RGB from BGR 
      mask  = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)
      wr = w * self.resize_ratio
      hr = h * self.resize_ratio
    
      image = cv2.resize(image, (wr, hr))
      mask  = cv2.resize(mask,  (wr, hr))

      filename = str(index) + ".png"
      out_imagefile = os.path.join(output_images_dir, filename)
      out_maskfile  = os.path.join(output_masks_dir, filename)

      cv2.imwrite(out_imagefile, image)
      cv2.imwrite(out_maskfile,  mask)
     
if __name__ == "__main__":
  try:
   
    output_dir        = "./Upscaled-Cityscapes"
    output_images_dir = "./Upscaled-Cityscapes/images"
    output_masks_dir  = "./Upscaled-Cityscapes/masks"
  
    if os.path.exists(output_dir):
      shutil.rmtree(output_dir)
    os.makedirs(output_dir)
    os.makedirs(output_images_dir)
    os.makedirs(output_masks_dir)

    images_dir = "./cityscapes/img/"
    masks_dir  = "./cityscapes/label/"

    resizer = Resizer()
    resizer.generate(images_dir, masks_dir, 
                        output_images_dir, 
                        output_masks_dir)
  except:
    traceback.print_exc()


