import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# --- Setup Paths and Data Generators (Kept the same) ---

# Paths
# NOTE: The path for saving the model needs to be updated for Colab/Drive,
# as "C:\Users\sriva..." is a local Windows path.
train_dir = r"C:\Users\sriva\Deep_learning_project\dataset\train"
val_dir   = r"C:\Users\sriva\Deep_learning_project\dataset\test"
save_path = r"C:\Users\sriva\Deep_learning_project\model"

# Data Generators (with augmentations)
# Using slightly reduced target size for custom CNNs often helps speed
TARGET_SIZE = (128, 128) # Changed from (224, 224) to (128, 128)

train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=TARGET_SIZE,
    color_mode='rgb',
    batch_size=32,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=TARGET_SIZE,
    color_mode='rgb',
    batch_size=32,
    class_mode='categorical'
)

print("\nClass mapping:", train_generator.class_indices)

# --- Custom CNN Architecture (Replaced MobileNetV2) ---

num_classes = train_generator.num_classes
input_shape = TARGET_SIZE + (3,) # (128, 128, 3)

model = Sequential([
    # Block 1: 32 Filters
    Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Block 2: 64 Filters
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Block 3: 128 Filters
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    Dropout(0.25),

    # Fully Connected Layers (Classifier)
    Flatten(),
    Dense(512, activation='relu'),
    Dropout(0.5),
    Dense(num_classes, activation='softmax')
])

# --- Compilation and Training (Updated learning rate for custom CNN) ---

model.compile(optimizer=Adam(learning_rate=0.001), # Slightly higher LR is often fine for smaller models
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# Training
history = model.fit(
    train_generator,
    epochs=10, # Keep epochs same for comparison
    validation_data=val_generator
)

# Save model
model.save(save_path)

print("Model saved successfully to:", save_path)