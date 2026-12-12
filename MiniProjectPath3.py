#MiniProjectPath3
import numpy as np
import matplotlib.pyplot as plt
# Import datasets, classifiers and performance metrics
from sklearn import datasets, svm, metrics
from sklearn.model_selection import train_test_split
#import models
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt
import copy
from sklearn.decomposition import KernelPCA


rng = np.random.RandomState(1)
digits = datasets.load_digits()
images = digits.images
labels = digits.target

#Get our training data
X_train, X_test, y_train, y_test = train_test_split(images, labels, test_size=0.6, shuffle=False)

def dataset_searcher(number_list,images,labels):
  #insert code that when given a list of integers, will find the labels and images
  #and put them all in numpy arrary (at the same time, as training and testing data)

  images_nparray = []
  labels_nparray = []
  for number in number_list:
    index = np.where(labels == number)[0][0]
    images_nparray.append(images[index])
    labels_nparray.append(labels[index])
  return np.array(images_nparray), np.array(labels_nparray)
  #return images_nparray, labels_nparray


def print_numbers(images,labels):
  #insert code that when given images and labels (of numpy arrays)
  #the code will plot the images and their labels in the title. 
  plt.figure(figsize=(2 * len(images), 3))
  for i in range(len(images)):
    plt.subplot(1, len(images), i + 1)
    plt.imshow(images[i].reshape(8, 8), cmap='gray', vmin=0, vmax=16)
    plt.title(str(labels[i]))
    plt.axis('off')
  plt.tight_layout()
  plt.show()

class_numbers = [2,0,8,7,5]
#Part 1
class_number_images , class_number_labels = dataset_searcher(class_numbers, images, labels)
#Part 2
for image, label in zip(class_number_images, class_number_labels):
  print("Digit:", label)
  print(image)
print_numbers(class_number_images , class_number_labels )


model_1 = GaussianNB()

#however, before we fit the model we need to change the 8x8 image data into 1 dimension
# so instead of having the Xtrain data beign of shape 718 (718 images) by 8 by 8
# the new shape would be 718 by 64
X_train_reshaped = X_train.reshape(X_train.shape[0], -1)

#Now we can fit the model
model_1.fit(X_train_reshaped, y_train)
#Part 3 Calculate model1_results using model_1.predict()
X_test_reshaped = X_test.reshape(X_test.shape[0], -1)
model1_results = model_1.predict(X_test_reshaped)


def OverallAccuracy(results, actual_values):
  #Calculate the overall accuracy of the model (out of the predicted labels, how many were correct?)
  Accuracy = np.mean(np.asarray(results) == np.asarray(actual_values))
  return Accuracy


# Part 4
Model1_Overall_Accuracy = OverallAccuracy(model1_results, y_test)
print("The overall results of the Gaussian model is " + str(Model1_Overall_Accuracy))


#Part 5
allnumbers = [0,1,2,3,4,5,6,7,8,9]
allnumbers_images, allnumbers_labels = dataset_searcher(allnumbers, X_test, y_test)
allnumbers_reshaped = allnumbers_images.reshape(len(allnumbers_images), -1)
model1_number_results = model_1.predict(allnumbers_reshaped)
print("Clean GaussianNB predictions:", model1_number_results)
print_numbers(allnumbers_images, model1_number_results)



#Part 6
#Repeat for K Nearest Neighbors
model_2 = KNeighborsClassifier(n_neighbors=10)
model_2.fit(X_train_reshaped, y_train)
model2_results = model_2.predict(X_test_reshaped)
print("Clean KNN accuracy:", OverallAccuracy(model2_results, y_test))
model2_number_results = model_2.predict(allnumbers_reshaped)
print("Clean KNN predictions:", model2_number_results)
print_numbers(allnumbers_images, model2_number_results)

#Repeat for the MLP Classifier
model_3 = MLPClassifier(random_state=0)
model_3.fit(X_train_reshaped, y_train)
model3_results = model_3.predict(X_test_reshaped)
print("Clean MLP accuracy:", OverallAccuracy(model3_results, y_test))
model3_number_results = model_3.predict(allnumbers_reshaped)
print("Clean MLP predictions:", model3_number_results)
print_numbers(allnumbers_images, model3_number_results)



#Part 8
#Poisoning
# Code for generating poison data. There is nothing to change here.
noise_scale = 10.0
poison = rng.normal(scale=noise_scale, size=X_train.shape)

X_train_poison = X_train + poison


#Part 9-11
#Determine the 3 models performance but with the poisoned training data X_train_poison and y_train instead of X_train and y_train
X_train_poison_reshaped = X_train_poison.reshape(X_train_poison.shape[0], -1)

model_1 = GaussianNB()
model_1.fit(X_train_poison_reshaped, y_train)
model1_poisoned_results = model_1.predict(X_test_reshaped)
print("Poisoned GaussianNB accuracy:", OverallAccuracy(model1_poisoned_results, y_test))
model1_poisoned_number_results = model_1.predict(allnumbers_reshaped)
print("Poisoned GaussianNB predictions:", model1_poisoned_number_results)
print_numbers(allnumbers_images, model1_poisoned_number_results)

model_2 = KNeighborsClassifier(n_neighbors=10)
model_2.fit(X_train_poison_reshaped, y_train)
model2_poisoned_results = model_2.predict(X_test_reshaped)
print("Poisoned KNN accuracy:", OverallAccuracy(model2_poisoned_results, y_test))
model2_poisoned_number_results = model_2.predict(allnumbers_reshaped)
print("Poisoned KNN predictions:", model2_poisoned_number_results)
print_numbers(allnumbers_images, model2_poisoned_number_results)

model_3 = MLPClassifier(random_state=0)
model_3.fit(X_train_poison_reshaped, y_train)
model3_poisoned_results = model_3.predict(X_test_reshaped)
print("Poisoned MLP accuracy:", OverallAccuracy(model3_poisoned_results, y_test))
model3_poisoned_number_results = model_3.predict(allnumbers_reshaped)
print("Poisoned MLP predictions:", model3_poisoned_number_results)
print_numbers(allnumbers_images, model3_poisoned_number_results)



#Part 12-13
# Denoise the poisoned training data, X_train_poison. 
# hint --> Suggest using KernelPCA method from sklearn library, for denoising the data. 
# When fitting the KernelPCA method, the input image of size 8x8 should be reshaped into 1 dimension
# So instead of using the X_train_poison data of shape 718 (718 images) by 8 by 8, the new shape would be 718 by 64

kpca = KernelPCA(n_components=20, kernel='rbf', gamma=0.0001,
                 fit_inverse_transform=True, alpha=0.01, random_state=1)
X_train_encoded = kpca.fit_transform(X_train_poison_reshaped)
X_train_denoised = np.clip(kpca.inverse_transform(X_train_encoded), 0, 16)
print("Poisoned reconstruction MSE:", np.mean((X_train_poison_reshaped - X_train_reshaped)**2))
print("Denoised reconstruction MSE:", np.mean((X_train_denoised - X_train_reshaped)**2))

indices = [np.where(y_train == number)[0][0] for number in class_numbers]
print_numbers(X_train[indices], y_train[indices])
print_numbers(X_train_poison[indices], y_train[indices])
print_numbers(X_train_denoised[indices], y_train[indices])



#Part 14-15
#Determine the 3 models performance but with the denoised training data, X_train_denoised and y_train instead of X_train_poison and y_train
#Explain how the model performances changed after the denoising process.

model_1 = GaussianNB()
model_1.fit(X_train_denoised, y_train)
model1_denoised_results = model_1.predict(X_test_reshaped)
print("Denoised GaussianNB accuracy:", OverallAccuracy(model1_denoised_results, y_test))
model1_denoised_number_results = model_1.predict(allnumbers_reshaped)
print("Denoised GaussianNB predictions:", model1_denoised_number_results)
print_numbers(allnumbers_images, model1_denoised_number_results)

model_2 = KNeighborsClassifier(n_neighbors=10)
model_2.fit(X_train_denoised, y_train)
model2_denoised_results = model_2.predict(X_test_reshaped)
print("Denoised KNN accuracy:", OverallAccuracy(model2_denoised_results, y_test))
model2_denoised_number_results = model_2.predict(allnumbers_reshaped)
print("Denoised KNN predictions:", model2_denoised_number_results)
print_numbers(allnumbers_images, model2_denoised_number_results)

model_3 = MLPClassifier(random_state=0)
model_3.fit(X_train_denoised, y_train)
model3_denoised_results = model_3.predict(X_test_reshaped)
print("Denoised MLP accuracy:", OverallAccuracy(model3_denoised_results, y_test))
model3_denoised_number_results = model_3.predict(allnumbers_reshaped)
print("Denoised MLP predictions:", model3_denoised_number_results)
print_numbers(allnumbers_images, model3_denoised_number_results)
