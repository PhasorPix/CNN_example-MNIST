import torch.nn as torch_nn


# Outputs a bank of num_output_layers convolutional filters (feature maps). Each output filter is generated
# using a 3D kernel of size kernel_edge x kernel_edge x num_input_layers, convolved over the input bank with
# a step size of stride, and then followed by a normalization step and a non-linear activation function
class ConvolutionalBlock(torch_nn.Module):
    def __init__(self, num_input_layers, num_output_layers, kernel_edge, stride):
        super().__init__()

        self.kernel_edge = kernel_edge
        self.stride = stride
        self.conv = torch_nn.Conv2d(num_input_layers, num_output_layers, kernel_edge, stride)
        self.bn = torch_nn.BatchNorm2d(num_output_layers)
        self.activation = torch_nn.GELU()

    def forward(self, convolution_input_bank):
        convolved_input = self.conv(convolution_input_bank)
        normalized_convolved_input = self.bn(convolved_input)
        convolution_output_bank = self.activation(normalized_convolved_input)
        return convolution_output_bank


# A set of convolutional blocks that extracts features from the images and then passes them to the hidden layer
class ConvolutionalNetwork(torch_nn.Module):
    IMAGE_COLOR_CHANNELS = 1
    CONV_BLOCK_1_FILTERS = 64
    CONV_BLOCK_2_FILTERS = 128
    CONV_BLOCK_3_FILTERS = 128
    HIDDEN_LAYER_NEURONS = 128
    CONV_KERNEL_EDGE = 3
    CONV_STRIDE = 1
    POOLING_KERNEL_EDGE = 2
    POOLING_STRIDE = 2
    DROPOUT_RATE = 0.25
    NUM_OUTPUT_LOGITS = 10

    # Spatial dimensions through the interleaved feature extractor:
    # 28 -> conv1: 26 -> pool: 13 -> conv2: 11 -> pool: 5 -> conv3: 3.
    FEATURE_EXTRACTOR_OUTPUT_SIZE = 3 * 3

    def __init__(self):
        super().__init__()

        self.conv_block_1 = ConvolutionalBlock(self.IMAGE_COLOR_CHANNELS, self.CONV_BLOCK_1_FILTERS,
                                               self.CONV_KERNEL_EDGE, self.CONV_STRIDE)

        self.conv_block_2 = ConvolutionalBlock(self.CONV_BLOCK_1_FILTERS, self.CONV_BLOCK_2_FILTERS,
                                               self.CONV_KERNEL_EDGE, self.CONV_STRIDE)

        self.conv_block_3 = ConvolutionalBlock(self.CONV_BLOCK_2_FILTERS, self.CONV_BLOCK_3_FILTERS,
                                               self.CONV_KERNEL_EDGE, self.CONV_STRIDE)

        self.max_pool = torch_nn.MaxPool2d(self.POOLING_KERNEL_EDGE, self.POOLING_STRIDE)

        self.hidden_batch_norm = torch_nn.BatchNorm1d(self.HIDDEN_LAYER_NEURONS)
        self.activation = torch_nn.GELU()
        self.dropout = torch_nn.Dropout(self.DROPOUT_RATE)

        self.input_weight_matrix = torch_nn.Linear(
            self.CONV_BLOCK_3_FILTERS * self.FEATURE_EXTRACTOR_OUTPUT_SIZE,
            self.HIDDEN_LAYER_NEURONS,
        )
        self.output_weight_matrix = torch_nn.Linear(self.HIDDEN_LAYER_NEURONS, self.NUM_OUTPUT_LOGITS)

    def forward(self, image_batch):
        batch_size = image_batch.size(0)

        # First convolutional block: extract low-level features (edges, textures)
        low_level_feature_map = self.conv_block_1(image_batch)

        # Pool before the next convolution to reduce spatial dimensions
        pooled_low_level_features = self.max_pool(low_level_feature_map)

        # Second convolutional block: build on the pooled low-level features
        mid_level_feature_map = self.conv_block_2(pooled_low_level_features)

        # Pool again before extracting the highest-level features
        pooled_mid_level_features = self.max_pool(mid_level_feature_map)

        # Third convolutional block: extract higher-level features (shapes, patterns)
        high_level_feature_map = self.conv_block_3(pooled_mid_level_features)

        # Flatten the final feature maps for input to the fully connected layers
        flattened_features = high_level_feature_map.reshape(batch_size, -1)

        # Hidden layer: learn complex feature combinations
        hidden_layer_output = self.input_weight_matrix(flattened_features)
        normalized_hidden = self.hidden_batch_norm(hidden_layer_output)
        activated_hidden = self.activation(normalized_hidden)

        # Apply dropout for regularization
        regularized_hidden = self.dropout(activated_hidden)

        # Output layer: produce logits for each digit class (0-9)
        digit_logits = self.output_weight_matrix(regularized_hidden)

        return digit_logits
