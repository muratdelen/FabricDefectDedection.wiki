<div>
<h1>Estimation Fabric Defect Using Convolution Neural Networks</h1>
<p><em>Abstract</em>—Fabric defect classification is traditionally achieved by human visual examination, which is inefficient and labor-intensive. Therefore, using intelligent and automated methods to solve this problem has become a hot research topic. With the increasing diversity of fabric defects, it is urgent to design effective methods to classify defects with a higher accuracy, which can contribute to ensuring the fabric products' quality. A fabric inspection system is a specialized computer vision system used to detect fabric defects for quality assurance. In this paper, a convolution neural networks algorithm was developed for an on-loom fabric defect inspection system by combining the techniques of image pre-processing, fabric motif determination, candidate defect map generation, and convolutional neural networks (CNNs).</p>

<p>Keywords—fabric defect estimation, tensorflow, convolutional neural network, classification</p>

<h1>I.Introduction</h1>

<p>In the textile industry, fabric defects represent an important problem in the quality control of textile manufacturing. Fabric defect detection and classification are the main methods used to ensure the quality of the fabric. Fabric defect classification is a vitally important process in the fabric quality evaluation, which can provide the defect information needed to adjust the machines and improve the processing technology. In the field of computer vision, the study of fabric defects has been a hot topic. Conventionally, fabric defects are evaluated by visual inspections of trained workers in accordance with human-made classification standards. Fabric defect classification remains a research issue and faces some difficulties due to the following three reasons. Firstly, new classes of fabric defects may be introduced with the growing application of fabric. Secondly, the similarities among different classes of fabric defects and the intraclass diversities of fabric defects make their discriminations challenging. Finally, different fibers, patterns and organizations of fabrics also make defect classification difficult.</p>

<h1>II.Neural networks</h1>

<h2>A.Convolutional Neural Networks</h2>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/1.jpg"><br>
Fig. 1. A simple convolutional neural networks</p>

<p>In deep learning, a convolutional neural network (CNN, or ConvNet) is a class of deep neural networks, most commonly applied to analyzing visual imagery. They are also known as shift invariant or space invariant artificial neural networks (SIANN), based on their shared-weights architecture and translation invariance characteristics. They have applications in image and video recognition, recommender systems, image classification, medical image analysis, and natural language processing.</p>

<p>CNNs are regularized versions of multilayer perceptrons. Multilayer perceptrons usually mean fully connected networks, that is, each neuron in one layer is connected to all neurons in the next layer. The "fully-connectedness" of these networks makes them prone to overfitting data. Typical ways of regularization include adding some form of magnitude measurement of weights to the loss function. CNNs take a different approach towards regularization: they take advantage of the hierarchical pattern in data and assemble more complex patterns using smaller and simpler patterns. Therefore, on the scale of connectedness and complexity, CNNs are on the lower extreme.</p>

<p>There are four main operations in the convolutional neural networks shown in Figure 1 above: Convolution, Non Linearity (ReLU), Pooling or Sub Sampling, Classification (Fully Connected Layer)</p>

<h2>B.The Convolutional Neural Networks Step</h2>

<p>When programming a CNN, the input is a tensor with shape (number of images) x (image width) x (image height) x (image depth). Then after passing through a convolutional layer, the image becomes abstracted to a feature map, with shape (number of images) x (feature map width) x (feature map height) x (feature map channels). A convolutional layer within a neural network should have the following attributes:</p>

<p>Convolutional kernels defined by a width and height (hyper-parameters). The number of input channels and output channels (hyper-parameter). The depth of the Convolution filter (the input channels) must be equal to the number channels (depth) of the input feature map.</p>

<p>Every image can be considered as a matrix of pixel values. Consider a 5 x 5 image whose pixel values are only 0 and 1 (note that for a grayscale image, pixel values range from 0 to 255, the green matrix below is a special case where pixel values are only 0 and 1).</p>

<p align="center"><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/2.jpg"></p>

<p align="center">Fig. 2. Pixel of image example</p>

<p align="center"><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/3.jpg" style="width: 74px; height: 63px;">&nbsp;</p>

<p align="center">Fig. 3. filter example</p>

<p align="center"><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/4.jpg" style="width: 268px; height: 196px;">&nbsp;</p>

<p align="center">Fig. 4. The Convolution operation. The output matrix is called Convolved Feature or Feature Map</p>

<p>Then, the Convolution of the 5 x 5 image and the 3 x 3 matrix can be computed as shown in the animation in Figure 4.</p>

<p>In CNN terminology, the 3×3 matrix is called a ‘filter’ or ‘kernel’ or ‘feature detector’ and the matrix formed by sliding the filter over the image and computing the dot product is called the ‘Convolved Feature’ or ‘Activation Map’ or the ‘Feature Map‘. It is important to note that filters acts as feature detectors from the original input image</p>

<h2>C.Introducing Non Linearity (ReLU)</h2>

<p>An additional operation called ReLU has been used after every Convolution operation in Figure 1 above. ReLU stands for Rectified Linear Unit and is a non-linear operation.</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/5.jpg" style="width: 537px; height: 168px;"></p>

<p align="center">Fig. 5. The ReLU operation</p>

<p>ReLU is an element wise operation (applied per pixel) and replaces all negative pixel values in the feature map by zero. The purpose of ReLU is to introduce non-linearity in our ConvNet, since most of the real-world data we would want our ConvNet to learn would be non-linear (Convolution is a linear operation – element wise matrix multiplication and addition, so we account for non-linearity by introducing a non-linear function like ReLU).</p>

<p align="center"><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/6.jpg" style="width: 748px; height: 280px;">&nbsp;Fig. 6. The ReLU operation result on image</p>

<p>Other nonlinear functions such as tanh or sigmoid can also be used instead of ReLU, but ReLU has been found to perform better in most situations.</p>

<h2>D.The Pooling Step</h2>

<p>Spatial Pooling (also called subsampling or down sampling) reduces the dimensionality of each feature map but retains the most important information. Spatial Pooling can be of different types: Max, Average, Sum etc.</p>

<p style="margin-left:14.4pt;">&nbsp;</p>

<p>In case of Max Pooling, we define a spatial neighborhood (for example, a 2×2 window) and take the largest element from the rectified feature map within that window. Instead of taking the largest element we could also take the average (Average Pooling) or sum of all elements in that window. In practice, Max Pooling has been shown to work better.</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/7.jpg" style="width: 494px; height: 421px;"></p>

<p align="center">Fig. 7. Max Pooling.</p>

<p>Slided our 2 x 2 window by 2 cells (also called ‘stride’) and take the maximum value in each region. As shown in Figure 7, this reduces the dimensionality of our feature map.</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/8.jpg" style="width: 401px; height: 219px;">&nbsp;</p>

<p align="center">Fig. 8. Pooling applied to Rectified Feature Maps</p>

<p align="center">In the network shown in Figure 8, pooling operation is applied separately to each feature map (notice that, due to this, we get three output maps from three input maps).</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/9.jpg" style="width: 748px; height: 319px;"></p>

<p align="center">Fig. 9. Max Pooling</p>

<p>Figure 9 shows the effect of Pooling on the Rectified Feature Map we received after the ReLU operation in Figure 6 above. The function of Pooling is to progressively reduce the spatial size of the input representation</p>

<h2>E.Fully Connected Layer</h2>

<p>The Fully Connected layer is a traditional Multi-Layer Perceptron that uses a softmax activation function in the output layer. The term “Fully Connected” implies that every neuron in the previous layer is connected to every neuron on the next layer.</p>

<p align="center"><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/10.jpg" style="width: 484px; height: 152px;">&nbsp;Fig. 10. Fully Connected Layer -each node is connected to every other node in the adjacent layer</p>

<p>The output from the convolutional and pooling layers represent high-level features of the input image. The purpose of the Fully Connected layer is to use these features for classifying the input image into various classes based on the training dataset. For example, the image classification task we set out to perform has four possible outputs as shown in Figure 10.</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/11.jpg" style="width: 606px; height: 294px;"></p>

<p align="center">Fig. 11. Visualizing Convolutional Neural Networks</p>

<h1>III.Fabrıc defect dedectıon</h1>

<h1><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/12.jpg"></h1>

<p align="center">Fig. 12. Classification of defect detection methods [10]</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/13.jpg" style="width: 625px; height: 534px;">&nbsp;</p>

<p align="center">Fig. 13. Summary of detection success rates of previous methods in statistical approach [1]</p>

<h2>A.Aitex Fabric Image Database</h2>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/14.jpg" style="width: 829px; height: 671px;"></p>

<p align="center">Fig. 14. Example of fabric defect [10]</p>

<p>The textile fabric database consists of 245 images of 7 different fabrics. There are 140 defect-free images, 20 for each type of fabric. With different types of defects, there are 105 images.</p>

<p>&nbsp;</p>

<p>Images have a size of 4096×256 pixels. Defective images have been denominated as follows: nnnn_ddd_ff.png, where nnnn&nbsp; is the image number, ddd is the defect code, and ff is the fabric code.</p>

<p>&nbsp;</p>

<p>There is a mask of defect, denominated as: nnnn_ddd_ff_mask.png, where white pixels represent the defect area of the defective image.</p>

<p>&nbsp;</p>

<h2>B.Use Cnn for&nbsp; Detect Detection</h2>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/15.jpg" style="width: 550px; height: 282px;">&nbsp;Fig. 15. The architecture of the new convolutional neural network. [2]</p>

<p>&nbsp;</p>

<p>&nbsp;</p>

<h2>C.Result of Cnn Model</h2>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/16.jpg" style="width: 520px; height: 612px;">&nbsp;Fig. 16. Convolutional Neural Networks Model.</p>

<p>In application with limited training data, transfer learning has been considered as a good solution. Transferring the fixed weights will obtain a good performance, when the source and target domains are similar.</p>

<p>&nbsp;</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/17.jpg" style="width: 539px; height: 190px;">&nbsp;Fig. 17. Result of Convolutional Neural Networks Model.</p>

<p>&nbsp;</p>

<p><img class="img-responsive d-block mx-auto" src="https://muratdelen.com/upload/admin/neural_networks/18.jpg" style="width: 537px; height: 204px;"></p>

<p align="center">Fig. 18. Result of Convolutional Neural Networks Model.</p>

<p>Created cnn model to detect fabric defect in figure 16. After train calculated loss an accuracy for train and test dataset.&nbsp; Train loss show as orange color and test loss show as blue color in figure 17. Train accuracy show as orange color and test accuracy show as blue color in figure 17.</p>

<p>Learning is firstly successful so train and test dataset accuracy is about 80% while epoch is 250. After epoch is 250, learning is slowly go up.</p>

<p>There is a dataset which is aitex fabric dataset for fabric detect. There is some article about fabric detection with convolution neural networks.</p>

<h2>D.References</h2>

<ol>
	<li value="NaN"><a href="https://www.sciencedirect.com/science/article/pii/S0262885611000230" target="_blank">Ngan, H. Y. T., et al. (2011). "Automated fabric defect detection—A review." Image and Vision Computing 29(7): 442-458</a></li>
	<li value="NaN"><a href="https://ieeexplore.ieee.org/document/8701450" target="_blank">Ouyang, W., et al. (2019). Fabric Defect Detection Using Activation Layer Embedded Convolutional Neural Network. 7: 70130-70140.</a></li>
	<li value="NaN"><a href="https://ieeexplore.ieee.org/document/6360960?arnumber=6360960" target="_blank">Schneider, D., et al. (2012). A vision based system for high precision online fabric defect detection, IEEE: 1494-1499.</a></li>
	<li value="NaN"><a href="https://www.mdpi.com/1424-8220/18/4/1064" target="_blank">Shuang, M., et al. (2018). "Automatic Fabric Defect Detection with a Multi-Scale Convolutional Denoising Autoencoder Network Model." Sensors (14248220) 18(4): 1064.</a></li>
	<li value="NaN"><a href="https://ieeexplore.ieee.org/document/8661668?arnumber=8661668" target="_blank">Sun, J., et al. (2019). "Surface Defects Detection Based on Adaptive Multiscale Image Collection and Convolutional Neural Networks." IEEE Transactions on Instrumentation and Measurement, Instrumentation and Measurement, IEEE Transactions on, IEEE Trans. Instrum. Meas. 68(12): 4787-4797.</a></li>
	<li value="NaN"><a href="https://journals.sagepub.com/doi/pdf/10.1177/0040517518813656" target="_blank">Wei, B., et al. (2019). A new method using the convolutional neural network with compressive sensing for fabric defect classification based on small sample sizes. 89: 3539-3555.</a></li>
	<li value="NaN"><a href="https://ieeexplore.ieee.org/document/8866625?arnumber=8866625" target="_blank">Zhang, M., et al. (2019). Two-step Convolutional Neural Network for Image Defect Detection, Technical Committee on Control Theory, Chinese Association of Automation: 8525-8530.</a></li>
	<li value="NaN"><a href="https://www.sciencedirect.com/science/article/pii/S092523121931505X" target="_blank">Zhao, Y., et al. (2019). "A Visual Long-short-term Memory Based Integrated CNN Model for Fabric Defect Image Classification." Neurocomputing.</a></li>
	<li value="NaN"><a href="https://www.aitex.es/afid" target="_blank">AITEX FABRIC IMAGE DATABASE</a></li>
	<li value="NaN"><a href="https://www.researchgate.net/publication/334068330_A_Public_Fabric_Database_for_Defect_Detection_Methods_and_Results" target="_blank">&nbsp;a&nbsp; public fabric image database for&nbsp;defect detection. Javier Silvestre-Blanes, Teresa Albero-Albero, Ignacio Miralles, Rubén Pérez-Llorens, Jorge Moreno AUTEX Research Journal, No. 4, 2019</a></li>
</ol>

<p>&nbsp;</p>

<pre>&nbsp;
import os
from shutil import copyfile
import cv2

from numpy import save, load
from random import seed, random

from matplotlib import pyplot
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Dense, Dropout, Flatten
from keras.optimizers import SGD, Adam
from keras.preprocessing.image import ImageDataGenerator

from keras.models import model_from_json
from keras.models import load_model
from keras.preprocessing import image
import numpy as np
##---------------------------------------------------------------------------------------------------------------------------------------------
# FOLDER INFORMATION
##---------------------------------------------------------------------------------------------------------------------------------------------
dataSetFolder = "dataset/"
dataSetOrginalFolder = dataSetFolder + "original/"
dataSetTrain = dataSetFolder + "train/"
dataSetTest = dataSetFolder + "test/"
dataSetNoDefectFolder = dataSetOrginalFolder + "NODefect_images/"
dataSetDefectFolder = dataSetOrginalFolder + "Defect_images/"
dataSetTestRatio = 0.25
print(os.listdir(dataSetFolder))
#image resize
imageHeight = 224 #25
imageWidth = 224 #400
# dateset categories
Categories = ["Defect","NoDefect"]
#epochs times
Epochs = 100
#tensorflow CNN model
model = Sequential()

##---------------------------------------------------------------------------------------------------------------------------------------------
# IMAGES INFORMATION AND PREPARE DATASET FROM ONE FOLDER OR TWO FOLDER
##---------------------------------------------------------------------------------------------------------------------------------------------
"""
showImages function show image to analyzed.
can be change image size
"""
#showImages(dataSetNoDefectFolder,100,20)
#showImages(dataSetNoDefectFolder)
#showImages(dataSetDefectFolder)
def showImages(image_folder, img_width=None, img_height=None):
&nbsp;&nbsp; &nbsp;i = 0
&nbsp;&nbsp; &nbsp;pyplot.figure(image_folder)
&nbsp;&nbsp; &nbsp;for image_full_name in os.listdir(image_folder):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;filename = image_folder + image_full_name
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.imread(filename)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if img_width != None and img_height != None:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.resize(image_data,(img_width, img_height))
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;pyplot.subplot(330 + 1 + i)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;pyplot.title(image_full_name)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;pyplot.imshow(image_data,)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;i += 1
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if(i == 9):break
&nbsp;&nbsp; &nbsp;# show the figure
&nbsp;&nbsp; &nbsp;pyplot.show()

"""
prepareDataSetAsData function set train and test dataset as data from defined dataset images folder.
data save as data_photos.npy and data_labels.npy&nbsp;
"""
#prepareDataSet(dataSetNoDefectFolder,dataSetDefectFolder,200,200)
def prepareDataSetAsData(img_folder, first_object_name, second_object_name, img_width=None, img_height=None):
&nbsp;&nbsp; &nbsp;print("Start to Prepare Dataset")
&nbsp;&nbsp; &nbsp;photos, labels = list(), list()
&nbsp;&nbsp; &nbsp;for image_full_name in os.listdir(img_folder):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;filename = img_folder + image_full_name&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if image_full_name.startswith(first_object_name):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;img_label = 0.0
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;elif image_full_name.startswith(second_object_name):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;img_label = 1.0
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;else:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;img_label = 0.0
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.imread(filename)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if img_width != None and img_height != None:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.resize(image_data,(img_width, img_height))
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;photos.append(image_data)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;labels.append(img_label)
&nbsp;&nbsp; &nbsp;save(dataSetFolder + "data_photos.npy",photos)
&nbsp;&nbsp; &nbsp;save(dataSetFolder + "data_labels.npy",labels)
&nbsp;&nbsp; &nbsp;print(photos.shape, labels.shape)

"""
prepareDataSetAsData2 function set train and test dataset as data from defined 2 dataset images folder.
data save as data_photos.npy and data_labels.npy&nbsp;
"""
#prepareDataSet2(dataSetNoDefectFolder,dataSetDefectFolder,200,200)
def prepareDataSetAsData2(first_object_folder, second_object_folder, img_width=None, img_height=None):
&nbsp;&nbsp; &nbsp;print("Start to Prepare Dataset")
&nbsp;&nbsp; &nbsp;photos, labels = list(), list()
&nbsp;&nbsp; &nbsp;for image_full_name in os.listdir(first_object_folder):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;filename = first_object_folder + image_full_name&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;img_label = 0.0
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.imread(filename)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if img_width != None and img_height != None:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.resize(image_data,(img_width, img_height))
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;photos.append(image_data)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;labels.append(img_label)
&nbsp;&nbsp; &nbsp;for image_full_name in os.listdir(second_object_folder):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;filename = second_object_folder + image_full_name&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;img_label = 1.0
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.imread(filename)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if img_width != None and img_height != None:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;image_data = cv2.resize(image_data,(img_width, img_height))
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;photos.append(image_data)
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;labels.append(img_label)
&nbsp;&nbsp; &nbsp;save(dataSetFolder + "data_photos.npy",photos)
&nbsp;&nbsp; &nbsp;save(dataSetFolder + "data_labels.npy",labels)
&nbsp;&nbsp; &nbsp;print(photos.shape, labels.shape)

"""
prepareDataSetAsImage function set train and test dataset as image from defined dataset images folder.
data save as data_photos.npy and data_labels.npy&nbsp;
"""
#prepareDataSetAsImage(dataSetOrginalFolder,"cat","dog")
def prepareDataSetAsImage(img_folder, first_object_name, second_object_name):
&nbsp;&nbsp; &nbsp;print("Start to Prepare Dataset")
&nbsp;&nbsp; &nbsp;# create directories
&nbsp;&nbsp; &nbsp;subdirs = ['train/', 'test/']
&nbsp;&nbsp; &nbsp;for subdir in subdirs:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;# create label subdirectories
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;labeldirs = [first_object_name + "/", second_object_name + "/"]
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;for labldir in labeldirs:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;newdir = dataSetFolder + subdir + labldir
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;os.makedirs(newdir, exist_ok=True)
&nbsp;&nbsp; &nbsp;# seed random number generator
&nbsp;&nbsp; &nbsp;seed(1)
&nbsp;&nbsp; &nbsp;# copy training dataset images into subdirectories
&nbsp;&nbsp; &nbsp;for image_full_name in os.listdir(img_folder):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;filename = img_folder + image_full_name &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory = dataSetFolder + "train/"
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if random() &lt; dataSetTestRatio :
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory = dataSetFolder + "test/"
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if image_full_name.startswith(first_object_name):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory += first_object_name + "/" + image_full_name
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;elif image_full_name.startswith(second_object_name):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory += second_object_name + "/" + image_full_name
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;copyfile(filename,save_directory)
&nbsp;&nbsp; &nbsp;print("Finish Dataset")

"""
prepareDataSetAsImage function set train and test dataset as image from defined dataset images folder.
data save as data_photos.npy and data_labels.npy&nbsp;
"""
#prepareDataSetAsImage2("cat",dataSetCatFolder,"dog",dataSetDogFolder)
def prepareDataSetAsImage2(first_object_name, first_object_folder, second_object_name, second_object_folder):
&nbsp;&nbsp; &nbsp;print("Start to Prepare Dataset")
&nbsp;&nbsp; &nbsp;# create directories
&nbsp;&nbsp; &nbsp;subdirs = ['train/', 'test/']
&nbsp;&nbsp; &nbsp;for subdir in subdirs:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;# create label subdirectories
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;labeldirs = [first_object_name + "/", second_object_name + "/"]
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;for labldir in labeldirs:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;newdir = dataSetFolder + subdir + labldir
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;os.makedirs(newdir, exist_ok=True)
&nbsp;&nbsp; &nbsp;# seed random number generator
&nbsp;&nbsp; &nbsp;seed(1)
&nbsp;&nbsp; &nbsp;# copy training dataset images into subdirectories
&nbsp;&nbsp; &nbsp;for image_full_name in os.listdir(first_object_folder):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;filename = first_object_folder + image_full_name &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory = dataSetFolder + "train/"&nbsp;&nbsp; &nbsp; &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if random() &lt; dataSetTestRatio :
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory = dataSetFolder + "test/"
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory += first_object_name + "/" + image_full_name
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;copyfile(filename,save_directory)
&nbsp;&nbsp; &nbsp;for image_full_name in os.listdir(second_object_folder):
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;filename = second_object_folder + image_full_name &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory = dataSetFolder + "train/"&nbsp;&nbsp; &nbsp; &nbsp;
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;if random() &lt; dataSetTestRatio :
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory = dataSetFolder + "test/"
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;save_directory += second_object_name + "/" + image_full_name
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;copyfile(filename,save_directory)
&nbsp;&nbsp; &nbsp;print("Finish Dataset")

"""
loadDatasetWithdata function load dataset from data
"""
def loadDatasetWithdata():
&nbsp;&nbsp; &nbsp;photos = load(dataSetFolder + "data_photos.npy")
&nbsp;&nbsp; &nbsp;labels = load(dataSetFolder + "data_labels.npy")
&nbsp;&nbsp; &nbsp;print(photos.shape,labels.shape)
&nbsp;&nbsp; &nbsp;return photos,labels
##---------------------------------------------------------------------------------------------------------------------------------------------
# &nbsp;DEFINE MODEL AND START TRAIN THE MODEL
##---------------------------------------------------------------------------------------------------------------------------------------------
"""
defineModel function defined model as CNN
can be create model use tensorflow backend for special problems
"""
def defineModel():
&nbsp;&nbsp; &nbsp;## Feature Learning
&nbsp;&nbsp; &nbsp;#1. &nbsp;block
&nbsp;&nbsp; &nbsp;model.add(Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same', input_shape=(imageHeight, imageWidth, 3)))
&nbsp;&nbsp; &nbsp;model.add(MaxPooling2D((2, 2)))
&nbsp;&nbsp; &nbsp;#2. &nbsp;block
&nbsp;&nbsp; &nbsp;model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
&nbsp;&nbsp; &nbsp;model.add(MaxPooling2D((2, 2)))
&nbsp;&nbsp; &nbsp;#3. &nbsp;block
&nbsp;&nbsp; &nbsp;model.add(Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
&nbsp;&nbsp; &nbsp;model.add(MaxPooling2D((2, 2)))
&nbsp;&nbsp; &nbsp;#4. &nbsp;block
&nbsp;&nbsp; &nbsp;model.add(Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
&nbsp;&nbsp; &nbsp;model.add(MaxPooling2D((2, 2)))
&nbsp;&nbsp; &nbsp;#5. &nbsp;block
&nbsp;&nbsp; &nbsp;model.add(Conv2D(512, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
&nbsp;&nbsp; &nbsp;model.add(MaxPooling2D((2, 2)))
&nbsp;&nbsp; &nbsp;#6. &nbsp;block
&nbsp;&nbsp; &nbsp;model.add(Conv2D(1024, (3, 3), activation='relu', kernel_initializer='he_uniform', padding='same'))
&nbsp;&nbsp; &nbsp;model.add(MaxPooling2D((2, 2)))

&nbsp;&nbsp; &nbsp;#model.add(Dropout(0.2))
&nbsp;&nbsp; &nbsp;## Classification
&nbsp;&nbsp; &nbsp;model.add(Flatten())
&nbsp;&nbsp; &nbsp;model.add(Dense(128, activation='relu', kernel_initializer='he_uniform'))&nbsp;&nbsp; &nbsp;
&nbsp;&nbsp; &nbsp;model.add(Dense(64, activation='relu', kernel_initializer='he_uniform'))&nbsp;&nbsp; &nbsp;
&nbsp;&nbsp; &nbsp;model.add(Dense(32, activation='relu', kernel_initializer='he_uniform'))&nbsp;&nbsp; &nbsp;&nbsp;
&nbsp;&nbsp; &nbsp;#model.add(Dense(16, activation='relu', kernel_initializer='he_uniform'))
&nbsp;&nbsp; &nbsp;#model.add(Dense(8, activation='relu', kernel_initializer='he_uniform'))
&nbsp;&nbsp; &nbsp;#model.add(Dense(4, activation='relu', kernel_initializer='he_uniform'))
&nbsp;&nbsp; &nbsp;#model.add(Dense(2, activation='relu', kernel_initializer='he_uniform'))
&nbsp;&nbsp; &nbsp;#model.add(Dropout(0.5))

&nbsp;&nbsp; &nbsp;model.add(Dense(1, activation='sigmoid'))
&nbsp;&nbsp; &nbsp;#opt = SGD(lr=0.01, momentum=0.99)
&nbsp;&nbsp; &nbsp;opt = SGD(lr=0.0001, momentum=0.99)
&nbsp;&nbsp; &nbsp;#opt = SGD(lr=0.0001, decay=1e-4, momentum=0.9, nesterov=True)
&nbsp;&nbsp; &nbsp;#model.add(Dense(1, activation=K.exp))
&nbsp;&nbsp; &nbsp;#model.add(Dense(1, activation='relu', kernel_initializer='he_uniform'))
&nbsp;&nbsp; &nbsp;#opt=Adam(lr=0.01)
&nbsp;&nbsp; &nbsp;model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
&nbsp;&nbsp; &nbsp;model.summary()
&nbsp;&nbsp; &nbsp;return model

"""
Show train and test information
"""
def summarizeDiagnostics(info):
&nbsp;&nbsp; &nbsp;# plot loss
&nbsp;&nbsp; &nbsp;pyplot.subplot(211)
&nbsp;&nbsp; &nbsp;pyplot.title('Cross Entropy Loss')
&nbsp;&nbsp; &nbsp;pyplot.plot(info.history['loss'], color='blue', label='train')
&nbsp;&nbsp; &nbsp;pyplot.plot(info.history['val_loss'], color='orange', label='test')
&nbsp;&nbsp; &nbsp;# plot accuracy
&nbsp;&nbsp; &nbsp;pyplot.subplot(212)
&nbsp;&nbsp; &nbsp;pyplot.title('Classification Accuracy')
&nbsp;&nbsp; &nbsp;pyplot.plot(info.history['accuracy'], color='blue', label='train')
&nbsp;&nbsp; &nbsp;pyplot.plot(info.history['val_accuracy'], color='orange', label='test')
&nbsp;&nbsp; &nbsp;# save plot to file
&nbsp;&nbsp; &nbsp;pyplot.savefig('train_info_plot.png')
&nbsp;&nbsp; &nbsp;pyplot.close()

"""
after prepare model and dataset, started train.
"""
def runTrainTest():
&nbsp;&nbsp; &nbsp;# get model
&nbsp;&nbsp; &nbsp;model = defineModel()
&nbsp;&nbsp; &nbsp;# create data generator
&nbsp;&nbsp; &nbsp;train_datagen = ImageDataGenerator(rescale=1.0 / 255.0, width_shift_range=0.1, height_shift_range=0.1, horizontal_flip=True)
&nbsp;&nbsp; &nbsp;test_datagen = ImageDataGenerator(rescale=1.0 / 255.0)
&nbsp;&nbsp; &nbsp;# prepare iterators
&nbsp;&nbsp; &nbsp;train_it = train_datagen.flow_from_directory(dataSetTrain, class_mode='binary', batch_size=64, target_size=(imageHeight, imageWidth))
&nbsp;&nbsp; &nbsp;test_it = test_datagen.flow_from_directory(dataSetTest, class_mode='binary', batch_size=64, target_size=(imageHeight, imageWidth))
&nbsp;&nbsp; &nbsp;# fit model
&nbsp;&nbsp; &nbsp;print("Start Train")
&nbsp;&nbsp; &nbsp;history = model.fit_generator(train_it, steps_per_epoch=len(train_it), validation_data=test_it, validation_steps=len(test_it), epochs=Epochs, verbose=1)
&nbsp;&nbsp; &nbsp;# evaluate model
&nbsp;&nbsp; &nbsp;_, acc = model.evaluate_generator(test_it, steps=len(test_it), verbose=0)
&nbsp;&nbsp; &nbsp;print('Result&gt;&gt; %.3f' % (acc * 100.0))
&nbsp;&nbsp; &nbsp;# serialize weights to HDF5
&nbsp;&nbsp; &nbsp;model_json = model.to_json()
&nbsp;&nbsp; &nbsp;with open("model.json", "w") as json_file:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;json_file.write(model_json)
&nbsp;&nbsp; &nbsp;model.save("model.h5")
&nbsp;&nbsp; &nbsp;model.save_weights("model_weights.h5")
&nbsp;&nbsp; &nbsp;print("Saved model to disk")
&nbsp;&nbsp; &nbsp;#model.save_widths('models/augmented_30_epochs.h5')
&nbsp;&nbsp; &nbsp;# learning curves
&nbsp;&nbsp; &nbsp;summarizeDiagnostics(history)

#showImages(dataSetNoDefectFolder,100,20)
#showImages(dataSetNoDefectFolder)
#showImages(dataSetDefectFolder)
#prepareDataSetAsImage2("NoDefect",dataSetNoDefectFolder,"Defect",dataSetDefectFolder)
runTrainTest()

##---------------------------------------------------------------------------------------------------------------------------------------------
# LOAD MODEL AND TEST DATASET IMAGES
##---------------------------------------------------------------------------------------------------------------------------------------------
def load_image(img_path, show=False):
&nbsp;&nbsp; &nbsp;# (height, width, channels)
&nbsp; &nbsp; img = image.load_img(img_path, target_size=(imageHeight, imageWidth, 3))
&nbsp;&nbsp; &nbsp; # (1, height, width, channels), add a dimension because the model expects this shape: (batch_size, height, width) &nbsp;&nbsp;
&nbsp; &nbsp; img_tensor = image.img_to_array(img) &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;
&nbsp; &nbsp; img_tensor = np.expand_dims(img_tensor, axis=0) &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;# channels)
&nbsp; &nbsp; img_tensor /= 255.&nbsp;
&nbsp; &nbsp; if show:
&nbsp; &nbsp; &nbsp; &nbsp; pyplot.imshow(img_tensor[0]) &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp; &nbsp;&nbsp;
&nbsp; &nbsp; &nbsp; &nbsp; pyplot.axis('off')
&nbsp; &nbsp; &nbsp; &nbsp; pyplot.show()
&nbsp; &nbsp; return img_tensor
#load model from saved folder
model = load_model("model.h5")
image_folder = "dataset/test/Defect/"
defect_count = 0
nodefect_count = 0
#load test dataset images and show result
for image_full_name in os.listdir(image_folder):
&nbsp;&nbsp; &nbsp;filename = image_folder + image_full_name
&nbsp;&nbsp; &nbsp;new_image = load_image(filename)
&nbsp;&nbsp; &nbsp;pred = model.predict(new_image)
&nbsp;&nbsp; &nbsp;if pred &gt; 0.5:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;nodefect_count += 1
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;pred_int = 1
&nbsp;&nbsp; &nbsp;else:
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;defect_count += 1
&nbsp;&nbsp; &nbsp;&nbsp;&nbsp; &nbsp;pred_int = 0
&nbsp;&nbsp; &nbsp;result = Categories[pred_int]
&nbsp;&nbsp; &nbsp;print(image_full_name,pred,pred_int,result)

print("Defect: " + str(defect_count))
print("NoDefect: " + str(nodefect_count))</pre>

<p>&nbsp;</p>

<p><a class="btn btn-block" href="https://muratdelen.com/neural-networks">Web Page.</a></p>
</div>