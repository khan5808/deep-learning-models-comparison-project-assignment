#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Install and import libraries 
get_ipython().system('pip install tensorflow')

import tensorflow as tf
from tensorflow.keras import datasets, layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


# In[2]:


#Load and Preprocess data 
(x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

x_train, x_test = x_train / 255.0, x_test / 255.0

y_train_cat = to_categorical(y_train, 10)
y_test_cat = to_categorical(y_test, 10)


# In[3]:


#View Sample Images 
class_names = ['airplane','automobile','bird','cat','deer',
               'dog','frog','horse','ship','truck']

plt.figure(figsize=(10,10))
for i in range(25):
    plt.subplot(5,5,i+1)
    plt.imshow(x_train[i])
    plt.title(class_names[int(y_train[i])])
    plt.axis('off')

plt.suptitle("Sample CIFAR-10 Images")
plt.show()


#Build a SimCNN model 
def build_simcnn():
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation='relu'),

        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10)
    ])
    return model

simcnn = build_simcnn()

simcnn.compile(
    optimizer='adam',
    loss=tf.keras.losses.CategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)


# In[4]:


#Train SimCNN model 
history_simcnn = simcnn.fit(
    x_train, y_train_cat,
    epochs=10,
    batch_size=32,
    validation_data=(x_test, y_test_cat)
)


# In[5]:


#Evaluate SimCNN model 
test_loss, test_acc = simcnn.evaluate(x_test, y_test_cat)
print("SimCNN Test Accuracy:", test_acc)


# In[6]:


#Resize images for preprocessing 
def resize_images(images):
    return tf.image.resize(images, (32, 32))

# Process images in smaller batches to avoid memory issues
batch_size = 16  # Adjust this based on your available memory

# Process training images in batches
x_train_res = []
for i in range(0, len(x_train), batch_size):
    batch = x_train[i:i+batch_size]
    x_train_res.append(resize_images(batch))
x_train_res = tf.concat(x_train_res, axis=0)  # Combine all batches

# Process test images in batches
x_test_res = []
for i in range(0, len(x_test), batch_size):
    batch = x_test[i:i+batch_size]
    x_test_res.append(resize_images(batch))
x_test_res = tf.concat(x_test_res, axis=0)  # Combine all batches


# In[22]:


#Build ResNet50 model 
base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(32,32,3))

for layer in base_model.layers:
    layer.trainable = False

model_resnet = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
])

model_resnet.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# In[23]:


#Train ResNet50 model
history_resnet = model_resnet.fit(
    x_train_res, y_train_cat,
    epochs=10,
    batch_size=32,
    validation_data=(x_test_res, y_test_cat)
)


# In[24]:


#Evaluate ResNet50 model 
test_loss_res, test_acc_res = model_resnet.evaluate(x_test_res, y_test_cat)
print("ResNet Accuracy:", test_acc_res)


# In[32]:


#Fine-tuning the model 
for layer in base_model.layers[-30:]:
    layer.trainable = True

model_resnet.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=1e-3),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

history_resnet_custom = model_resnet.fit(
    x_train_res, y_train_cat,
    epochs=10,
    batch_size=32,
    validation_data=(x_test_res, y_test_cat)
)

test_loss_custom, test_acc_custom = model_resnet.evaluate(x_test_res, y_test_cat)
print("Custom ResNet Accuracy:", test_acc_custom)


# In[33]:


# Metrics table (Epoch)
simcnn_df = pd.DataFrame(history_simcnn.history)
resnet_df = pd.DataFrame(history_resnet.history)
custom_df = pd.DataFrame(history_resnet_custom.history)

simcnn_df


# In[34]:


#Accuracy plots 
plt.figure(figsize=(8,5))

plt.plot(history_simcnn.history['accuracy'], label='SimCNN Train')
plt.plot(history_simcnn.history['val_accuracy'], label='SimCNN Val')

plt.plot(history_resnet.history['accuracy'], label='ResNet Train')
plt.plot(history_resnet.history['val_accuracy'], label='ResNet Val')

plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Accuracy Comparison")
plt.show()


# In[35]:


#Confusion Matrix and Metrics (SimCNN)
y_pred_simcnn = simcnn.predict(x_test)
y_pred_simcnn = np.argmax(y_pred_simcnn, axis=1)

cm = confusion_matrix(y_test, y_pred_simcnn)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("SimCNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("Classification Report (SimCNN):")
print(classification_report(y_test, y_pred_simcnn, target_names=class_names))


# In[36]:


# Confusion Matrix and Metrics (ResNet50)
y_pred_resnet = model_resnet.predict(x_test_res)
y_pred_resnet = np.argmax(y_pred_resnet, axis=1)

cm_res = confusion_matrix(y_test, y_pred_resnet)

plt.figure(figsize=(8,6))
sns.heatmap(cm_res, annot=True, fmt='d', cmap='Greens',
            xticklabels=class_names,
            yticklabels=class_names)
plt.title("ResNet50 Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("Classification Report (ResNet50):")
print(classification_report(y_test, y_pred_resnet, target_names=class_names))


# In[37]:


#Final Tables Results 
results = pd.DataFrame({
    'Model': ['SimCNN', 'ResNet50', 'Custom ResNet50'],
    'Train Accuracy': [
        max(history_simcnn.history['accuracy']),
        max(history_resnet.history['accuracy']),
        max(history_resnet_custom.history['accuracy'])
    ],
    'Validation Accuracy': [
        max(history_simcnn.history['val_accuracy']),
        max(history_resnet.history['val_accuracy']),
        max(history_resnet_custom.history['val_accuracy'])
    ],
    'Test Accuracy': [
        test_acc,
        test_acc_res,
        test_acc_custom
    ]
})

results


# In[38]:


#Hyperparameter table 
params_table = pd.DataFrame({
    'Parameter': [
        'Batch Size','Epochs','Steps Per Epoch','Validation Steps',
        'Optimizer','Learning Rate','Decay','Momentum'
    ],
    'SimCNN': [
        32,10,len(x_train)//64,len(x_test)//64,
        'Adam','0.001','Default','Default'
    ],
    'ResNet50': [
        32,10,len(x_train_res)//64,len(x_test_res)//64,
        'Adam','0.001','Default','Default'
    ],
    'Custom ResNet50': [
        32,10,len(x_train_res)//64,len(x_test_res)//64,
        'SGD','0.001','Default','Default'
    ]
})

params_table


# In[ ]:




