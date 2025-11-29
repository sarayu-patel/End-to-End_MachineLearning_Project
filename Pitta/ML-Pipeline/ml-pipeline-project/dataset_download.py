import os
import kagglehub

#here we are setting the Path of the file to save from the kagglecache
os.environ["KAGGLEHUB_CACHE"] = "./data/raw"

path = kagglehub.dataset_download("johnsmith88/heart-disease-dataset")

print("Path to dataset files:", path)



