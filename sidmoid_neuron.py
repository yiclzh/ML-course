import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Input
import numpy as np


print(tf.__version__)
X_dummy = np.random.rand(5, 3)
model = Sequential([
    Input(shape=(3,)),
    Dense(units=1, activation='sigmoid', input_shape=(3,))
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print(model.predict(X_dummy))
print(model.summary())




