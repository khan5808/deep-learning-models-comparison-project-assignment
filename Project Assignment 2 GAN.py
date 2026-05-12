#!/usr/bin/env python
# coding: utf-8

# In[1]:


#Import Libraries
import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import time
import os
from IPython import display

print("TensorFlow Version:", tf.__version__)


# In[2]:


# SECTION 2: LOAD AND PREPROCESS MNIST DATASET
# ============================================================

(train_images, train_labels), (_, _) = tf.keras.datasets.mnist.load_data()

print("Training Images Shape:", train_images.shape)

# Normalize images to [-1, 1]
train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype('float32')
train_images = (train_images - 127.5) / 127.5

BUFFER_SIZE = 60000
BATCH_SIZE = 256

train_dataset = tf.data.Dataset.from_tensor_slices(train_images)\
                               .shuffle(BUFFER_SIZE)\
                               .batch(BATCH_SIZE)


# In[3]:


# SECTION 3: HYPERPARAMETERS
# ============================================================

# Baseline parameters
NOISE_DIM = 100
EPOCHS_LIST = [1, 5, 10]


# In[4]:


# SECTION 4: GENERATOR MODEL (BASELINE)
# Uses LeakyReLU activations
# ============================================================

def make_generator_model():
    model = tf.keras.Sequential()

    model.add(layers.Dense(7 * 7 * 256, use_bias=False, input_shape=(NOISE_DIM,)))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU())

    model.add(layers.Reshape((7, 7, 256)))

    model.add(layers.Conv2DTranspose(
        128, (5, 5),
        strides=(1, 1),
        padding='same',
        use_bias=False
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU())

    model.add(layers.Conv2DTranspose(
        64, (5, 5),
        strides=(2, 2),
        padding='same',
        use_bias=False
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.LeakyReLU())

    model.add(layers.Conv2DTranspose(
        1, (5, 5),
        strides=(2, 2),
        padding='same',
        use_bias=False,
        activation='tanh'
    ))

    return model

generator = make_generator_model()

generator.summary()


# In[5]:


# SECTION 5: DISCRIMINATOR MODEL
# ============================================================

def make_discriminator_model():
    model = tf.keras.Sequential()

    model.add(layers.Conv2D(
        64, (5, 5),
        strides=(2, 2),
        padding='same',
        input_shape=[28, 28, 1]
    ))
    model.add(layers.LeakyReLU())
    model.add(layers.Dropout(0.3))

    model.add(layers.Conv2D(
        128, (5, 5),
        strides=(2, 2),
        padding='same'
    ))
    model.add(layers.LeakyReLU())
    model.add(layers.Dropout(0.3))

    model.add(layers.Flatten())
    model.add(layers.Dense(1))

    return model

discriminator = make_discriminator_model()

discriminator.summary()


# In[6]:


# SECTION 6: LOSS FUNCTIONS AND OPTIMIZERS
# ============================================================

cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=True)

# Discriminator Loss
def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    total_loss = real_loss + fake_loss
    return total_loss

# Generator Loss
def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

# Optimizers
generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)


# In[7]:


# SECTION 7: CHECKPOINTS
# ============================================================

checkpoint_dir = './training_checkpoints'

checkpoint_prefix = os.path.join(checkpoint_dir, "ckpt")

checkpoint = tf.train.Checkpoint(
    generator_optimizer=generator_optimizer,
    discriminator_optimizer=discriminator_optimizer,
    generator=generator,
    discriminator=discriminator
)


# In[8]:


# SECTION 8: TRAINING STEP
# ============================================================

@tf.function
def train_step(images):

    noise = tf.random.normal([BATCH_SIZE, NOISE_DIM])

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:

        generated_images = generator(noise, training=True)

        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

    gradients_of_generator = gen_tape.gradient(
        gen_loss,
        generator.trainable_variables
    )

    gradients_of_discriminator = disc_tape.gradient(
        disc_loss,
        discriminator.trainable_variables
    )

    generator_optimizer.apply_gradients(
        zip(gradients_of_generator, generator.trainable_variables)
    )

    discriminator_optimizer.apply_gradients(
        zip(gradients_of_discriminator, discriminator.trainable_variables)
    )

    return gen_loss, disc_loss



# In[9]:


# SECTION 9: IMAGE GENERATION FUNCTION
# ============================================================

num_examples_to_generate = 16

seed = tf.random.normal([num_examples_to_generate, NOISE_DIM])

def generate_and_save_images(model, epoch, test_input):

    predictions = model(test_input, training=False)

    fig = plt.figure(figsize=(4, 4))

    for i in range(predictions.shape[0]):

        plt.subplot(4, 4, i + 1)

        img = predictions[i, :, :, 0] * 127.5 + 127.5

        plt.imshow(img, cmap='gray')
        plt.axis('off')

    plt.suptitle(f"Generated Images at Epoch {epoch}")

    plt.show()



# In[10]:


# SECTION 10: TRAINING LOOP
# ============================================================

generator_losses = []
discriminator_losses = []

def train(dataset, epochs):

    start_time = time.time()

    for epoch in range(epochs):

        start = time.time()

        gen_loss_list = []
        disc_loss_list = []

        for image_batch in dataset:

            gen_loss, disc_loss = train_step(image_batch)

            gen_loss_list.append(gen_loss)
            disc_loss_list.append(disc_loss)

        generator_losses.append(np.mean(gen_loss_list))
        discriminator_losses.append(np.mean(disc_loss_list))

        display.clear_output(wait=True)

        generate_and_save_images(generator,
                                 epoch + 1,
                                 seed)

        print(f"Epoch {epoch+1}/{epochs}")
        print(f"Generator Loss: {np.mean(gen_loss_list):.4f}")
        print(f"Discriminator Loss: {np.mean(disc_loss_list):.4f}")
        print(f"Time for epoch: {time.time()-start:.2f} sec\n")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % 5 == 0:
            checkpoint.save(file_prefix=checkpoint_prefix)

    total_time = time.time() - start_time

    print("Training Complete")
    print(f"Total Training Time: {total_time:.2f} seconds")


# In[11]:


# SECTION 11: BASELINE EXPERIMENTS
# Compare 1, 5, and 10 Epochs
# ============================================================

for epochs in EPOCHS_LIST:

    print("="*60)
    print(f"TRAINING BASELINE MODEL FOR {epochs} EPOCHS")
    print("="*60)

    # Reinitialize models
    generator = make_generator_model()
    discriminator = make_discriminator_model()

    generator_optimizer = tf.keras.optimizers.Adam(1e-4)
    discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)

    train(train_dataset, epochs)


# In[12]:


# SECTION 12: LOSS PLOTS
# ============================================================

plt.figure(figsize=(10,5))

plt.plot(generator_losses, label='Generator Loss')
plt.plot(discriminator_losses, label='Discriminator Loss')

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Generator and Discriminator Loss")

plt.legend()
plt.grid(True)

plt.show()


# In[13]:


# SECTION 13: MODIFIED GENERATOR WITH ReLU
# Part (b)
# ============================================================

def make_relu_generator_model():

    model = tf.keras.Sequential()

    model.add(layers.Dense(7 * 7 * 256, use_bias=False, input_shape=(NOISE_DIM,)))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Reshape((7, 7, 256)))

    model.add(layers.Conv2DTranspose(
        128, (5, 5),
        strides=(1, 1),
        padding='same',
        use_bias=False
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Conv2DTranspose(
        64, (5, 5),
        strides=(2, 2),
        padding='same',
        use_bias=False
    ))
    model.add(layers.BatchNormalization())
    model.add(layers.ReLU())

    model.add(layers.Conv2DTranspose(
        1, (5, 5),
        strides=(2, 2),
        padding='same',
        use_bias=False,
        activation='tanh'
    ))

    return model

# Train ReLU Generator Model
generator = make_relu_generator_model()
discriminator = make_discriminator_model()

generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)

print("="*60)
print("TRAINING ReLU GENERATOR MODEL")
print("="*60)

train(train_dataset, epochs=10)


# In[18]:


# SECTION 14: HYPERPARAMETER EXPERIMENTS
# Part (c)
# ============================================================

# Modified Hyperparameters
NEW_NOISE_DIM = 128
NEW_BATCH_SIZE = 128
NEW_LEARNING_RATE = 0.0002
NEW_BETA_1 = 0.5

seed = tf.random.normal([num_examples_to_generate, NOISE_DIM])

print("="*60)
print("HYPERPARAMETER EXPERIMENT")
print("="*60)

print(f"Noise Dimension: {NEW_NOISE_DIM}")
print(f"Batch Size: {NEW_BATCH_SIZE}")
print(f"Learning Rate: {NEW_LEARNING_RATE}")
print(f"Momentum (beta_1): {NEW_BETA_1}")

def train_step(images):

    noise = tf.random.normal([tf.shape(images)[0], NEW_NOISE_DIM])  # FIX batch size issue

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:

        generated_images = generator(noise, training=True)

        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

    gradients_of_generator = gen_tape.gradient(
        gen_loss, generator.trainable_variables
    )

    gradients_of_discriminator = disc_tape.gradient(
        disc_loss, discriminator.trainable_variables
    )

    generator_optimizer.apply_gradients(
        zip(gradients_of_generator, generator.trainable_variables)
    )

    discriminator_optimizer.apply_gradients(
        zip(gradients_of_discriminator, discriminator.trainable_variables)
    )

    return gen_loss, disc_loss

# Create new dataset
new_dataset = tf.data.Dataset.from_tensor_slices(train_images)\
                             .shuffle(BUFFER_SIZE)\
                             .batch(NEW_BATCH_SIZE)

# Update global variables
NOISE_DIM = NEW_NOISE_DIM
BATCH_SIZE = NEW_BATCH_SIZE

# Rebuild models
generator = make_generator_model()
discriminator = make_discriminator_model()

# New optimizers
generator_optimizer = tf.keras.optimizers.Adam(
    learning_rate=NEW_LEARNING_RATE,
    beta_1=NEW_BETA_1
)

discriminator_optimizer = tf.keras.optimizers.Adam(
    learning_rate=NEW_LEARNING_RATE,
    beta_1=NEW_BETA_1
)

# Train model
train(new_dataset, epochs=10)


# In[19]:


# SECTION 15: FINAL IMAGE GENERATION
# ============================================================

noise = tf.random.normal([16, NOISE_DIM])

generated_images = generator(noise, training=False)

fig = plt.figure(figsize=(6, 6))

for i in range(generated_images.shape[0]):

    plt.subplot(4, 4, i + 1)

    plt.imshow(
        generated_images[i, :, :, 0] * 127.5 + 127.5,
        cmap='gray'
    )

    plt.axis('off')

plt.suptitle("Final Generated MNIST Digits")

plt.show()


# In[ ]:




