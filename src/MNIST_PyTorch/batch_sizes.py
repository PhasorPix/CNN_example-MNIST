import math


# Increase the batch size during training so we follow the gradient less accurately at first (to allow
# more exploration) and more accurately later (to zero in on the local minimum)
class BatchSizeManager:
    BATCH_SIZES = [64, 128, 256, 512]

    @staticmethod
    def get_batch_size(epoch):
        batch_index = min(math.floor(epoch / 5), len(BatchSizeManager.BATCH_SIZES) - 1)
        return BatchSizeManager.BATCH_SIZES[batch_index]
