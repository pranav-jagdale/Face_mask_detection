import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'   # optional: hide oneDNN message

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense

from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

# -----------------------------
# PARAMETERS
# -----------------------------
INIT_LR = 1e-4
EPOCHS = 10
BATCH_SIZE = 16
IMG_SIZE = (224, 224)

DATASET_PATH = "data"  # change if needed

# -----------------------------
# DATA GENERATORS
# -----------------------------
dataGen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

trainGen = dataGen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training"
)

valGen = dataGen.flow_from_directory(
    DATASET_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation"
)

# -----------------------------
# LOAD MOBILENETV2
# -----------------------------
baseModel = MobileNetV2(
    input_shape=(224, 224, 3),
    weights="imagenet",
    include_top=False
)



# Freeze base model
for layer in baseModel.layers:
    layer.trainable = False

# -----------------------------
# BUILD HEAD MODEL
# -----------------------------
headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten()(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(2, activation="softmax")(headModel)

model = Model(inputs=baseModel.input, outputs=headModel)

# -----------------------------
# COMPILE MODEL
# -----------------------------
opt = Adam(learning_rate=INIT_LR)
model.compile(
    loss="binary_crossentropy",
    optimizer=opt,
    metrics=["accuracy"]
)

# -----------------------------
# TRAIN MODEL
# -----------------------------
print("[INFO] Training model...")
history = model.fit(
    trainGen,
    validation_data=valGen,
    epochs=EPOCHS
)

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("mask_detector.keras")
print("[INFO] Model saved as mask_detector.model")
