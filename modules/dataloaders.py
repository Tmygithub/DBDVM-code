import os
import shutil
from sklearn.model_selection import train_test_split
from torchvision import transforms

# Step 2: Define the function to balance and split the dataset
def balance_and_split_data(dataset, validation_split=0.15, test_split=0.15):
    dataset_size = len(dataset)
    test_size = int(test_split * dataset_size)
    val_size = int(validation_split * dataset_size)
    train_size = dataset_size - test_size - val_size

    # Balance classes
    train_indices, temp_indices = train_test_split(range(dataset_size), test_size=(val_size + test_size),
                                                   stratify=dataset.anomaly_labels)
    val_indices, test_indices = train_test_split(temp_indices, test_size=test_size,
                                                 stratify=dataset.anomaly_labels[temp_indices])

    return train_indices, val_indices, test_indices


# Step 3: Define the function to save images into directories
def save_images(dataset, indices, folder):
    if os.path.exists(folder):
        shutil.rmtree(folder)
    os.makedirs(folder)

    for idx in indices:
        gps_data, gps_label, img_L, img_R, img_label_L, img_label_R, anomaly_label = dataset[idx]

        img_L_path = os.path.join(folder, f"{idx}_L.jpg")
        img_R_path = os.path.join(folder, f"{idx}_R.jpg")

        transforms.ToPILImage()(img_L).save(img_L_path)
        transforms.ToPILImage()(img_R).save(img_R_path)