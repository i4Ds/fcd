from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, Conv1D, Conv2D, MaxPooling1D, MaxPooling2D, UpSampling2D, Conv2DTranspose
from tensorflow.keras.layers import Dropout, GaussianDropout, GaussianNoise 
from tensorflow.keras.layers import Flatten, Activation, Dense, Reshape, LeakyReLU, PReLU, ReLU
from tensorflow.keras.layers import BatchNormalization, LayerNormalization
from tensorflow.keras.activations import gelu, swish
from tensorflow.keras.regularizers import l1, l2
from tensorflow.keras import regularizers
from tensorflow.keras.models import Model

from .filters import GaussianFilter


def up_ae_gaus():
    model = Sequential([
        Input(shape=(48,)),
        
        Dense(128),
        PReLU(),
        LayerNormalization(),
        Dense(256),
        PReLU(),
        LayerNormalization(),
        Dense(512),
        PReLU(),
        LayerNormalization(),

        # Adjust the reshape dimensions as necessary
        Reshape((8, 8, 8)),
        
        # Upsampling and Conv2D Layers for Upsampling
        UpSampling2D(),  # 8x8 to 16x16
        Conv2D(128, kernel_size=5, padding='same'),
        BatchNormalization(),
        PReLU(),
        
        UpSampling2D(),  # 16x16 to 32x32
        Conv2D(64, kernel_size=5, padding='same'),
        BatchNormalization(),
        PReLU(),
        
        UpSampling2D(),  # 32x32 to 64x64
        Conv2D(32, kernel_size=5, padding='same'),
        BatchNormalization(),
        PReLU(),
        
        UpSampling2D(),  # 64x64 to 128x128
        Conv2D(16, kernel_size=5, padding='same'),
        BatchNormalization(),
        PReLU(),
        
        # Output Layer for the 128x128 image
        Conv2D(1, kernel_size=5, activation='sigmoid', padding='same'),

        # Apply Gaussian Filter to smooth the predictions
        # sigma = (k-1)/6
        GaussianFilter(kernel_size=5, sigma=0.7)
    ])

    return model

