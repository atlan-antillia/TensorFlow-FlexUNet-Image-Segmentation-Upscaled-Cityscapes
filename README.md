<h2>TensorFlow-FlexUNet-Image-Segmentation-Upscaled-Cityscapes (2026/12/27)</h2>
Toshiyuki Arai<br>
Software Laboratory antillia.com<br><br>
This is the first experiment of Image Segmentation for <b>Upscaled-Cityscapes</b>
 based on
our <a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">TensorFlowFlexUNet Model</a>
 (<b>TensorFlow Flexible UNet Image Segmentation Model for Multiclass</b>) and a 768x288-pixels 
<b>Upscaled-Cityscapes-ImageMask-Dataset</b>
</a> 
 which was derived by us
 from the Kaggle dataset
<br><br>
<a href="https://www.kaggle.com/datasets/shuvoalok/cityscapes/data">
<b>cityscapes dataset</b>
</a> <br>
by Dev-ShuvoAlok.
<br><br>
<hr>
<b>Actual Image Segmentation for Cityscapes Images of 768x288 pixels</b><br>
As shown below, the images predicted by this segmentation model's inference method are somewhat similar to the 
ground truth mask images, although they differ in fine details. <br>
<br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/top_segmentation.png" width="1024" height="auto">
<br>
<!--
<table>
<tr>
<th width="320" height="auto">Input: image</th>
<th width="320" height="auto">Mask (ground_truth)</th>
<th width="320" height="auto">Prediction: inferred_mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/11778.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/11778.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/11778.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/11717.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/11717.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/11717.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/12139.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/12139.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/12139.png" width="320" height="auto"></td>
</tr>
</table>
-->
<br>
In this experiment, we used the following 19 classes-color-mapping-table for the mask annotations.
For more detail of the labels of the cityscapes, please refer to <a href="https://github.com/mcordts/cityscapesScripts/blob/master/cityscapesscripts/helpers/labels.py">
labels.py</a>.  This mapping table is actually the same as the table of <b>KITTI semantic segmentation 19 classes colors</b> in 
<a href="https://github.com/atlan-antillia/TensorFlow-FlexUNet-Tiled-Image-Segmentation-KITTI-Stereo-2015">
TensorFlow-FlexUNet-Tiled-Image-Segmentation-KITTI-Stereo-2015</a>. <br><br>
<a id = "class_color_mapping_table"><b>class color mapping table</b></a><br><br>
<table border=1 style='border-collapse:collapse;' cellpadding='5'>
<tr><th>Indexed Color</th><th>Color</th><th>RGB</th><th>Class</th></tr>
<tr><td>0</td><td with='80' height='auto'><img src='./color_class_mapping/background.png' widith='40' height='25'></td><td>(0, 0, 0)</td><td>background</td></tr>
<tr><td>1</td><td with='80' height='auto'><img src='./color_class_mapping/road.png' widith='40' height='25'></td><td>(128, 64, 128)</td><td>road</td></tr>
<tr><td>2</td><td with='80' height='auto'><img src='./color_class_mapping/sidewalk.png' widith='40' height='25'></td><td>(244, 35, 232)</td><td>sidewalk</td></tr>
<tr><td>3</td><td with='80' height='auto'><img src='./color_class_mapping/building.png' widith='40' height='25'></td><td>(70, 70, 70)</td><td>building</td></tr>
<tr><td>4</td><td with='80' height='auto'><img src='./color_class_mapping/wall.png' widith='40' height='25'></td><td>(102, 102, 156)</td><td>wall</td></tr>
<tr><td>5</td><td with='80' height='auto'><img src='./color_class_mapping/fence.png' widith='40' height='25'></td><td>(190, 153, 153)</td><td>fence</td></tr>
<tr><td>6</td><td with='80' height='auto'><img src='./color_class_mapping/pole.png' widith='40' height='25'></td><td>(153, 153, 153)</td><td>pole</td></tr>
<tr><td>7</td><td with='80' height='auto'><img src='./color_class_mapping/traffic light.png' widith='40' height='25'></td><td>(250, 170, 30)</td><td>traffic light</td></tr>
<tr><td>8</td><td with='80' height='auto'><img src='./color_class_mapping/traffic sign.png' widith='40' height='25'></td><td>(220, 220, 0)</td><td>traffic sign</td></tr>
<tr><td>9</td><td with='80' height='auto'><img src='./color_class_mapping/vegetation.png' widith='40' height='25'></td><td>(107, 142, 35)</td><td>vegetation</td></tr>
<tr><td>10</td><td with='80' height='auto'><img src='./color_class_mapping/terrain.png' widith='40' height='25'></td><td>(152, 251, 152)</td><td>terrain</td></tr>
<tr><td>11</td><td with='80' height='auto'><img src='./color_class_mapping/sky.png' widith='40' height='25'></td><td>(70, 130, 180)</td><td>sky</td></tr>
<tr><td>12</td><td with='80' height='auto'><img src='./color_class_mapping/person.png' widith='40' height='25'></td><td>(220, 20, 60)</td><td>person</td></tr>
<tr><td>13</td><td with='80' height='auto'><img src='./color_class_mapping/rider.png' widith='40' height='25'></td><td>(255, 0, 0)</td><td>rider</td></tr>
<tr><td>14</td><td with='80' height='auto'><img src='./color_class_mapping/car.png' widith='40' height='25'></td><td>(0, 0, 142)</td><td>car</td></tr>
<tr><td>15</td><td with='80' height='auto'><img src='./color_class_mapping/truck.png' widith='40' height='25'></td><td>(0, 0, 70)</td><td>truck</td></tr>
<tr><td>16</td><td with='80' height='auto'><img src='./color_class_mapping/bus.png' widith='40' height='25'></td><td>(0, 60, 100)</td><td>bus</td></tr>
<tr><td>17</td><td with='80' height='auto'><img src='./color_class_mapping/train.png' widith='40' height='25'></td><td>(0, 80, 100)</td><td>train</td></tr>
<tr><td>18</td><td with='80' height='auto'><img src='./color_class_mapping/motorcycle.png' widith='40' height='25'></td><td>(0, 0, 230)</td><td>motorcycle</td></tr>
<tr><td>19</td><td with='80' height='auto'><img src='./color_class_mapping/bicycle.png' widith='40' height='25'></td><td>(119, 11, 32)</td><td>bicycle</td></tr>
</table>

<br>
<hr>
<br>
<h3>1. Dataset Citation</h3>
The dataset used here was derived from the following Kaggle dataset:<br><br>
<a href="https://www.kaggle.com/datasets/shuvoalok/cityscapes/data">
<b>cityscapes dataset</b>
</a> <br>
by Dev-ShuvoAlok.
<br><br>
The following explanation was taken the website above.
<br><br>
<b>About Dataset</b><br>
Cityscapes data (<a href="https://www.cityscapes-dataset.com/">dataset home page</a>) contains labeled videos taken from vehicles driven in Germany. 
This version is a processed subsample created as part of the 
<a href="https://phillipi.github.io/pix2pix/">Pix2Pix paper</a>. <br>
The dataset has still images from the original videos, and the semantic segmentation labels are shown in images alongside the original image. This is one of the best datasets around for semantic segmentation tasks.
<br><br>
For more detail, please refer to <a href="https://www.cityscapes-dataset.com/">The Cityscapes Dataset</a>
<br><br>
<b>License agreement</b><br>
This dataset is made freely available to academic and non-academic entities for non-commercial purposes such as academic research, teaching, scientific publications, or personal experimentation. Permission is granted to use the data given that you agree to the terms of use (above) and:
<br><br>
1. That the dataset comes “AS IS”, without express or implied warranty. Although every effort has been made to ensure accuracy, we (Daimler AG, MPI Informatics, TU Darmstadt) do not accept any responsibility for errors or omissions.
<br>
2. That you include a reference to the Cityscapes Dataset in any work that makes use of the dataset. For research papers, cite our preferred publication as listed on our website; for other media cite our preferred publication as listed on our website or link to the Cityscapes website.
<br>
3. That you do not distribute this dataset or modified versions. It is permissible to distribute derivative works in as far as they are abstract representations of this dataset (such as models trained on it or additional annotations that do not directly include any of our data) and do not allow to recover the dataset or something similar in character.
<br>
4. That you may not use the dataset or any derivative work for commercial purposes as, for example, licensing or selling the data, or using the data with a purpose to procure a commercial gain.
<br>
5. That all rights not expressly granted to you are reserved by us (Daimler AG, MPI Informatics, TU Darmstadt).
<br><br>
<h3>
2. Upscaled-Cityscapes ImageMask Dataset
</h3>
<h3>2.1 Download ImageMask Dataset</h3>
 If you would like to train this Upscaled-Cityscapes Segmentation model,
 please download the original dataset <a href="https://www.kaggle.com/datasets/shuvoalok/cityscapes/data">
 <b>cityscapes dataset</b>
</a>, and run a simple Python script <a href="./generator/resizer.py">resizer.py</a> which generates 
a dataset upscaled to three times the size of the original 256x96-pixels images and masks.
<br>
<pre>
./dataset
└─Upscaled-Cityscapes
    ├─test
    │   ├─images
    │   └─masks
    ├─train
    │   ├─images
    │   └─masks
    └─valid
         ├─images
         └─masks
</pre>
<br>
<b>Upscaled-Cityscapes Statistics</b><br>
<img src ="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/Upscaled-Cityscapes_Statistics.png" width="512" height="auto"><br>
<br>
As shown above, the number of images in the training and valid datasets is large enough to use for the
 training set of our segmentation model.
<br><br>
<h3>2.2 Train Sample Images and Masks</h3>
<b>Train_sample_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/train_images_sample.png" width="1024" height="auto">
<br>
<b>Train_sample_masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/train_masks_sample.png" width="1024" height="auto">
<br>
<h3>
3. Train TensorFlowFlexUNet Model
</h3>
 We trained the Upscaled-Cityscapes TensorFlowFlexUNet model using the following
<a href="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/train_eval_infer.config"> <b>train_eval_infer.config</b></a> file. <br>
Please move to ./projects/TensorFlowFlexUNet/Upscaled-Cityscapes and run the following bat file.<br>
<pre>
>1.train.bat
</pre>
This runs the following command.<br>
<pre>
>python ../../../src/TensorFlowFlexUNetTrainer.py ./train_eval_infer.config
</pre>
<hr>
<b>Model parameters</b><br>
Defined a small <b>base_filters=16 </b> and large <b>base_kernels=(11,11)</b> for the first Conv Layer of Encoder Block of 
<a href="./src/TensorFlowFlexUNet.py">TensorFlowFlexUNet.py</a> 
and a large <b>num_layers=8</b> (including a bridge between Encoder and Decoder Blocks).
<pre>
[model]
; You may specify your own UNet class derived from our TensorFlowFlexModel
model         = "TensorFlowFlexUNet"
generator     =  False
image_width    = 768
image_height   = 256
image_channels = 3
num_classes    = 20
base_filters   = 16
base_kernels   = (11,11)
num_layers     = 8
dropout_rate   = 0.05
dilation       = (1,1)
</pre>
<b>Learning rate</b><br>
Defined a small learning rate.  
<pre>
[model]
learning_rate  = 0.00007
</pre>
<b>Loss and metrics functions</b><br>
Specified "categorical_crossentropy" and <a href="./src/dice_coef_multiclass.py">"dice_coef_multiclass"</a>.<br>
<pre>
[model]
loss           = "categorical_crossentropy"
metrics        = ["dice_coef_multiclass"]
</pre>
<b>Dataset class</b><br>
Specifed <a href="./src/ImageCategorizedMaskDataset.py">ImageCategorizedMaskDataset</a> class.<br>
<pre>
[dataset]
class_name    = "ImageCategorizedMaskDataset"
</pre>
<br>
<b>Learning rate reducer callback</b><br>
Enabled the learning_rate_reducer callback and a small reducer_patience.
<pre> 
[train]
learning_rate_reducer = True
reducer_factor     = 0.4
reducer_patience   = 4
</pre>
<b>Early stopping callback</b><br>
Enabled early stopping callback with the patience parameter.
<pre>
[train]
patience      = 10
</pre>
<b>RGB Color map</b><br>
Specified RGB color map dict for Upscaled-Cityscapes 20 classes.<br>
<pre>
[mask]
mask_datatype= "categorized"
mask_file_format = ".png"
; Upscaled-Cityscapes RGB color map dict for 1+19 classes.
rgb_map = { (0, 0, 0):0, (128, 64, 128):1, (244, 35, 232):2, (70, 70, 70):3, (102, 102, 156):4, (190, 153, 153):5, (153, 153, 153):6, \
      (250, 170, 30):7, (220, 220, 0):8, (107, 142, 35):9, (152, 251, 152):10, (70, 130, 180):11, (220, 20, 60):12, (255, 0, 0):13, \
      (0, 0, 142):14, (0, 0, 70):15, (0, 60, 100):16, (0, 80, 100):17, (0, 0, 230):18, (119, 11, 32):19 }
</pre>

<b>Epoch change inference callback</b><br>
Enabled <a href="./src/EpochChangeInferencer.py">epoch_change_infer callback</a></b>.<br>
<pre>
[train]
epoch_change_infer       = True
epoch_change_infer_dir   =  "./epoch_change_infer"
num_infer_images         = 6
</pre>

By using this callback, on every epoch change, the inference procedure can be called
 for 6 images in the <b>mini_test</b> folder. This will help you confirm how the predicted mask changes 
 at each epoch during your training process.<br> 
<br> 
<!--
As shown below, early in the model training, the predicted masks from our FlexUNet segmentation model showed 
discouraging results.
 However, as training progressed through the epochs, the predictions gradually improved. 
 <br> 
<br>
-->
<b>Epoch_change_inference output at starting (epoch 1,2,3,4,5,6)</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/epoch_change_infer_at_start.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at middlepoint (epoch 19,20,21,22,23,24)</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/epoch_change_infer_at_middle.png" width="1024" height="auto"><br>
<br>
<b>Epoch_change_inference output at ending (epoch 43,44,45,46,47,48)</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/epoch_change_infer_at_end.png" width="1024" height="auto"><br>
<br>
In this experiment, the training process was stopped at epoch 48 by EarlyStoppingCallback.<br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/train_console_output_at_epoch48.png" width="1024" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/eval/train_metrics.csv">train_metrics.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/eval/train_metrics.png" width="520" height="auto"><br>
<br>
<a href="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/eval/train_losses.csv">train_losses.csv</a><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/eval/train_losses.png" width="520" height="auto"><br>
<br>
<h3>
4. Evaluation
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Upscaled-Cityscapes</b> folder,
and run the following bat file to evaluate the TensorFlowUNet model for Upscaled-Cityscapes.<br>
<pre>
>./2.evaluate.bat
</pre>
This runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetEvaluator.py ./train_eval_infer.config
</pre>

Evaluation console output:<br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/evaluate_console_output_at_epoch48.png" width="1024" height="auto">
<br><br>Image-Segmentation-Upscaled-Cityscapes

<a href="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/evaluation.csv">evaluation.csv</a><br>
The loss (categorical_focal_dice_loss) on this Upscaled-Cityscapes/test was not low, and dice_coef_hybrid was not high, as shown below.
<br>
<pre>
categorical_crossentropy,0.6593
dice_coef_multiclass,0.774
</pre>
<br>
<h3>
5. Inference
</h3>
Please move to <b>./projects/TensorFlowFlexUNet/Upscaled-Cityscapes</b> folder
and run the following bat file to infer segmentation regions for images using the trained TensorFlowUNet model for Upscaled-Cityscapes.<br>
<pre>
>./3.infer.bat
</pre>
This runs the following command.
<pre>
>python ../../../src/TensorFlowFlexUNetInferencer.py ./train_eval_infer.config
</pre>
<hr>
<b>mini_test_images</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/mini_test_images.png" width="1024" height="auto"><br>
<b>mini_test_mask(ground_truth)</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/mini_test_masks.png" width="1024" height="auto"><br>

<hr>
<b>Inferred test masks</b><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/mini_test_output.png" width="1024" height="auto"><br>
<br>
<hr>
<b>Enlarged images and masks for Cityscapes Images of 768x288 pixels</b><br>
As shown below, the images predicted by this segmentation model's inference method are somewhat similar to the 
ground truth mask images, although they differ in fine details.<br>
<br>
<a href = "#class_color_mapping_table"><b>class color mapping table</b></a><br><br>
<img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/asset/bottom_segmentation.png" width="1024" height="auto">

<!--
<table>
<tr>
<th width="320" height="auto">Image</th>
<th width="320" height="auto">Mask (ground_truth)</th>
<th width="320" height="auto">Inferred-mask</th>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/10794.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/10794.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/10794.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/12088.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/12088.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/12088.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/12450.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/12450.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/12450.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/11626.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/11626.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/11626.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/11808.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/11808.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/11808.png" width="320" height="auto"></td>
</tr>
<tr>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/images/13432.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test/masks/13432.png" width="320" height="auto"></td>
<td><img src="./projects/TensorFlowFlexUNet/Upscaled-Cityscapes/mini_test_output/13432.png" width="320" height="auto"></td>
</tr>
</table>
-->
<hr>
<br>
<h3>
References
</h3>
<b>1. TensorFlow-FlexUNet-Tiled-Image-Segmentation-KITTI-Stereo-2015 </b><br>
Toshiyuki Arai<br>
<a href="https://github.com/atlan-antillia/TensorFlow-FlexUNet-Tiled-Image-Segmentation-KITTI-Stereo-2015">
https://github.com/atlan-antillia/TensorFlow-FlexUNet-Tiled-Image-Segmentation-KITTI-Stereo-2015
</a>
<br><br>
<b>2. TensorFlow-FlexUNet-Image-Segmentation-CamVid-11-Classes </b><br>
Toshiyuki Arai<br>
<a href="https://github.com/atlan-antillia/TensorFlow-FlexUNet-Image-Segmentation-CamVid-11-Classes">
https://github.com/atlan-antillia/TensorFlow-FlexUNet-Image-Segmentation-CamVid-11-Classes
</a>
<br><br>
<b>3. TensorFlow-FlexUNet-Image-Segmentation-Model</b><br>
Toshiyuki Arai<br>
<a href="https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model">
https://github.com/sarah-antillia/TensorFlow-FlexUNet-Image-Segmentation-Model
</a>
<br><br>
