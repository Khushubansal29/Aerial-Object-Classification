from pathlib import Path
ROOT=Path(__file__).resolve().parent
def count(folder):
    return sum(1 for p in folder.iterdir() if p.is_file()) if folder.exists() else 0
def main():
    base=ROOT/"datasets"/"classification_dataset"
    print("CLASSIFICATION")
    total=0
    for split in ("train","valid","test"):
        for cls in ("bird","drone"):
            n=count(base/split/cls); print(f"{split:5s} {cls:5s}: {n}"); total+=n
    print("Total:",total)
    det=ROOT/"datasets"/"object_detection_Dataset"
    print("\\nOBJECT DETECTION")
    for split in ("train","valid","test"):
        print(f"{split:5s}: {count(det/split/'images')} images; {count(det/split/'labels')} label files")
if __name__=="__main__": main()
