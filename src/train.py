import os
from PIL import Image
import kagglehub

dataset_path = kagglehub.dataset_download(
    "masoudnickparvar/brain-tumor-mri-dataset"
)

training_path = os.path.join(dataset_path, "Training")
testing_path = os.path.join(dataset_path, "Testing")

valid_extensions = (".jpg", ".jpeg", ".png")

def inspect_dataset(folder_path, dataset_name):
    print(f"\n{dataset_name}")
    print("-" * 50)

    corrupted_files = []
    sizes = {}
    modes = {}

    for class_name in sorted(os.listdir(folder_path)):
        class_path = os.path.join(folder_path, class_name)

        if not os.path.isdir(class_path):
            continue

        files = [
            f for f in os.listdir(class_path)
            if f.lower().endswith(valid_extensions)
        ]

        print(f"\nClass: {class_name}")
        print(f"Images: {len(files)}")

        for filename in files:
            file_path = os.path.join(class_path, filename)

            try:
                with Image.open(file_path) as img:
                    sizes[img.size] = sizes.get(img.size, 0) + 1
                    modes[img.mode] = modes.get(img.mode, 0) + 1
                    img.verify()

            except Exception:
                corrupted_files.append(file_path)

    print("\nImage sizes found:")
    for size, count in sorted(sizes.items(), key=lambda x: -x[1])[:10]:
        print(f"{size}: {count}")

    print("\nImage modes:")
    for mode, count in modes.items():
        print(f"{mode}: {count}")

    print("\nCorrupted images:", len(corrupted_files))

    if corrupted_files:
        for file in corrupted_files[:10]:
            print(file)


inspect_dataset(training_path, "TRAINING DATASET")
inspect_dataset(testing_path, "TESTING DATASET")