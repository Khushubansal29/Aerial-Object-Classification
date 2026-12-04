from pathlib import Path
import json, time, argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets" / "classification_dataset"
MODEL_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def load_data():
    paths = [DATA_DIR / s for s in ("train", "valid", "test")]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Check datasets/classification_dataset folder.")
    train = tf.keras.utils.image_dataset_from_directory(paths[0], image_size=IMG_SIZE,
        batch_size=BATCH_SIZE, label_mode="binary", shuffle=True, seed=SEED)
    val = tf.keras.utils.image_dataset_from_directory(paths[1], image_size=IMG_SIZE,
        batch_size=BATCH_SIZE, label_mode="binary", shuffle=False)
    test = tf.keras.utils.image_dataset_from_directory(paths[2], image_size=IMG_SIZE,
        batch_size=BATCH_SIZE, label_mode="binary", shuffle=False)
    names = train.class_names
    if names != ["bird", "drone"]:
        raise ValueError(f"Expected alphabetical classes ['bird','drone']; found {names}")
    if val.class_names != names or test.class_names != names:
        raise ValueError("Train, validation and test class folders must match.")
    auto = tf.data.AUTOTUNE
    return train.prefetch(auto), val.prefetch(auto), test.prefetch(auto), names

def augmentation():
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomZoom(0.12),
        tf.keras.layers.RandomContrast(0.10)
    ], name="augmentation")

def build_cnn():
    inputs = tf.keras.Input(shape=(224,224,3))
    x = tf.keras.layers.Rescaling(1./255)(inputs)
    x = augmentation()(x)
    for f in (32,64,128):
        x = tf.keras.layers.Conv2D(f,3,padding="same",use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.20)(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128,activation="relu")(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    outputs = tf.keras.layers.Dense(1,activation="sigmoid")(x)
    model = tf.keras.Model(inputs,outputs,name="custom_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",metrics=["accuracy"])
    return model

def build_mobilenet():
    base = tf.keras.applications.MobileNetV2(input_shape=(224,224,3),
        include_top=False,weights="imagenet")
    base.trainable = False
    inputs = tf.keras.Input(shape=(224,224,3))
    x = augmentation()(inputs)
    x = tf.keras.layers.Rescaling(1./127.5,offset=-1)(x)
    x = base(x,training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(1,activation="sigmoid")(x)
    model = tf.keras.Model(inputs,outputs,name="mobilenetv2_transfer")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",metrics=["accuracy"])
    return model

def save_curves(history,name):
    h=history.history
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    ax[0].plot(h["accuracy"],label="Train"); ax[0].plot(h["val_accuracy"],label="Validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(h["loss"],label="Train"); ax[1].plot(h["val_loss"],label="Validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT_DIR/f"{name}_curves.png",dpi=150); plt.close(fig)

def evaluate(model,test_ds,class_names,name):
    y_true=np.concatenate([y.numpy().ravel() for _,y in test_ds]).astype(int)
    prob=model.predict(test_ds,verbose=0).ravel()
    y_pred=(prob>=0.5).astype(int)
    cm=confusion_matrix(y_true,y_pred,labels=[0,1])
    report=classification_report(y_true,y_pred,labels=[0,1],
        target_names=class_names,output_dict=True,zero_division=0)
    precision,recall,f1,_=precision_recall_fscore_support(
        y_true,y_pred,average="weighted",zero_division=0)
    fig,ax=plt.subplots(figsize=(5,4))
    sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",
        xticklabels=class_names,yticklabels=class_names,ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{name} test confusion matrix")
    fig.tight_layout(); fig.savefig(OUT_DIR/f"{name}_confusion_matrix.png",dpi=150); plt.close(fig)
    return {"model":name,"test_accuracy":float(accuracy_score(y_true,y_pred)),
        "precision_weighted":float(precision),"recall_weighted":float(recall),
        "f1_weighted":float(f1),"classification_report":report,
        "confusion_matrix":cm.tolist()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--cnn-epochs",type=int,default=12)
    parser.add_argument("--mobilenet-epochs",type=int,default=8)
    parser.add_argument("--batch-size",type=int,default=32)
    args=parser.parse_args()
    global BATCH_SIZE
    BATCH_SIZE=args.batch_size
    MODEL_DIR.mkdir(exist_ok=True); OUT_DIR.mkdir(exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)
    print("TensorFlow:",tf.__version__)
    train_ds,val_ds,test_ds,class_names=load_data()
    (OUT_DIR/"class_names.json").write_text(json.dumps(class_names,indent=2))
    configs=[("custom_cnn",build_cnn,args.cnn_epochs),
             ("mobilenetv2",build_mobilenet,args.mobilenet_epochs)]
    results=[]
    for name,builder,epochs in configs:
        print(f"\nTraining {name} for up to {epochs} epochs")
        model=builder()
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(MODEL_DIR/f"{name}.keras",
                monitor="val_accuracy",mode="max",save_best_only=True,verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=3,
                restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=0.3,
                patience=2,min_lr=1e-6)]
        start=time.time()
        history=model.fit(train_ds,validation_data=val_ds,epochs=epochs,callbacks=callbacks)
        elapsed=time.time()-start
        save_curves(history,name)
        best=tf.keras.models.load_model(MODEL_DIR/f"{name}.keras")
        result=evaluate(best,test_ds,class_names,name)
        result["best_validation_accuracy"]=float(max(history.history["val_accuracy"]))
        result["training_seconds"]=round(elapsed,2)
        results.append(result)
        print(f"{name}: test accuracy={result['test_accuracy']:.4f}, F1={result['f1_weighted']:.4f}")
    selected=max(results,key=lambda x:x["best_validation_accuracy"])
    report_sorted=sorted(results,key=lambda x:x["f1_weighted"],reverse=True)
    (OUT_DIR/"evaluation_results.json").write_text(json.dumps(report_sorted,indent=2))
    summary=[{k:v for k,v in r.items() if k not in ("classification_report","confusion_matrix")} for r in report_sorted]
    (OUT_DIR/"model_comparison.json").write_text(json.dumps(summary,indent=2))
    (MODEL_DIR/"best_model_name.txt").write_text(selected["model"])
    print("\nSelected app model (highest validation accuracy):",selected["model"])
    print("Results saved in outputs/. Do not claim a target accuracy unless your measured results support it.")

if __name__=="__main__":
    main()
