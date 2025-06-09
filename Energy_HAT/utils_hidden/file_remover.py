import os
import shutil

def remove_folder(folder_path):
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
        print(f"Folder {folder_path} is removed.")
    else:
        print(f"{folder_path} not exist.")
        
def remove_file(file_path):
    if os.path.exists(file_path):
        os.remove(file_path)
        print(f"File {file_path} is removed")
    else:
        print(f"{file_path} not exist.")