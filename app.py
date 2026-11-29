import os,sys,zipfile,tempfile,shutil,json
import streamlit as st
import pandas as pd
import numpy as np
import cv2
import joblib

sys.path.insert(0,os.path.join(os.path.dirname(__file__),"src"))
from research_train import train,save_feature_correlation_heatmap
from features import extract_features,FEATURE_NAMES

st.set_page_config(page_title="Research Spiral Analysis",page_icon="🌀",layout="wide")
MODEL_DIR="models"

@st.cache_resource
def load_cnn_model(path,modified_time):
    import tensorflow as tf
    return tf.keras.models.load_model(path)

st.title("🌀 Parkinson's Spiral Analysis")
st.caption("Research prototype • participant-separated evaluation • CNN + classical ML")

tabs=st.tabs(["🚀 Train Model","🔍 Analyze Spiral","📊 Research Results"])

with tabs[0]:
    st.subheader("Train from your dataset")
    st.info("Expected ZIP structure: control/ and parkinson/ folders. Filenames must identify participants consistently when a participant has multiple drawings.")
    z=st.file_uploader("Upload dataset ZIP",type=["zip"],key="dataset")
    if z and st.button("🚀 Train all models",type="primary"):
        with st.spinner("Training SVM, Random Forest, XGBoost and CNN using participant-separated fit/validation/test sets..."):
            tmp=tempfile.mkdtemp()
            try:
                zp=os.path.join(tmp,"dataset.zip")
                with open(zp,"wb") as f:
                    f.write(z.getbuffer())
                extract=os.path.join(tmp,"data")
                with zipfile.ZipFile(zp) as zz:
                    zz.extractall(extract)
                roots=[]
                for root,dirs,files in os.walk(extract):
                    if os.path.isdir(os.path.join(root,"control")) and os.path.isdir(os.path.join(root,"parkinson")):
                        roots.append(root)
                if not roots:
                    raise ValueError("ZIP must contain control/ and parkinson/ folders.")
                df,res,meta,bad=train(roots[0],MODEL_DIR)
                load_cnn_model.clear()
                st.success("Training completed.")
                st.write(f"Images: {len(df)} • Participants: {df.subject.nunique()}")
                st.metric("Model selected on validation data",meta["best_model"])
                st.caption("Selection uses validation balanced accuracy, then validation ROC-AUC. The held-out test set is not used to select the model.")
                st.dataframe(res,use_container_width=True,hide_index=True)
                lo,hi=meta["roc_auc_95ci"]
                st.write(f"Selected model held-out ROC-AUC 95% bootstrap interval: **{lo:.3f} – {hi:.3f}**")
                if bad:
                    st.warning(f"{len(bad)} images were skipped during feature extraction.")
            finally:
                shutil.rmtree(tmp,ignore_errors=True)

with tabs[1]:
    model_files=[
        ("SVM","svm.joblib"),
        ("Random Forest","random_forest.joblib"),
        ("XGBoost","xgboost.joblib"),
        ("CNN","cnn.keras")
    ]
    available=[(name,filename) for name,filename in model_files
               if os.path.exists(os.path.join(MODEL_DIR,filename))]
    if not available:
        st.warning("Train the models first.")
    else:
        upload=st.file_uploader("Upload a spiral drawing",type=["png","jpg","jpeg","bmp","webp"],key="spiral")
        if upload:
            raw=np.frombuffer(upload.getvalue(),np.uint8)
            image=cv2.imdecode(raw,cv2.IMREAD_COLOR)
            try:
                if image is None:
                    raise ValueError("The uploaded file could not be decoded as an image.")
                st.image(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),caption="Input drawing",width=420)
                metadata={}
                metadata_path=os.path.join(MODEL_DIR,"metadata.json")
                if os.path.exists(metadata_path):
                    with open(metadata_path,"r",encoding="utf-8") as f:
                        metadata=json.load(f)
                selected=metadata.get("best_model")
                thresholds=metadata.get("thresholds",{})
                feature_vector=None
                rows=[]
                for model_name,filename in available:
                    try:
                        if filename=="cnn.keras":
                            model_path=os.path.join(MODEL_DIR,filename)
                            model=load_cnn_model(model_path,os.path.getmtime(model_path))
                            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
                            gray=cv2.resize(gray,(128,128),interpolation=cv2.INTER_AREA)
                            tensor=(gray.astype("float32")/255.0)[None,...,None]
                            score=float(model.predict(tensor,verbose=0).reshape(-1)[0])
                            threshold=float(thresholds.get("CNN",metadata.get("cnn_threshold",0.5)))
                        else:
                            if feature_vector is None:
                                feature_vector,_=extract_features(image)
                            model=joblib.load(os.path.join(MODEL_DIR,filename))
                            score=float(model.predict_proba(feature_vector.reshape(1,-1))[0,1])
                            threshold=float(thresholds.get(model_name,0.5))
                        if abs(score-threshold)<=0.05:
                            prediction="Indeterminate"
                        elif score>=threshold:
                            prediction="Parkinson-side"
                        else:
                            prediction="Control-side"
                        rows.append({
                            "Model":model_name,
                            "Selected using validation": "✓" if model_name==selected else "",
                            "Decision":prediction,
                            "Decision threshold":f"{threshold:.3f}",
                            "Parkinson-class score":f"{score*100:.1f}%"
                        })
                    except Exception as error:
                        st.error(f"{model_name} prediction failed: {error}")
                if rows:
                    st.subheader("Model predictions for this drawing")
                    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
                    st.caption("The selected model is determined from participant-separated validation performance. Models are not ranked by their score on this individual image.")
                st.warning("Research use only: these model scores are not clinical probabilities and cannot diagnose Parkinson's disease.")
                if feature_vector is not None:
                    with st.expander("Handcrafted image features"):
                        st.dataframe(pd.DataFrame({"Feature":FEATURE_NAMES,"Value":feature_vector}),use_container_width=True)
            except Exception as error:
                st.error(str(error))

with tabs[2]:
    test_path=os.path.join(MODEL_DIR,"test_metrics.csv")
    validation_path=os.path.join(MODEL_DIR,"validation_metrics.csv")
    metadata_path=os.path.join(MODEL_DIR,"metadata.json")
    if os.path.exists(test_path):
        if os.path.exists(metadata_path):
            with open(metadata_path,"r",encoding="utf-8") as f:
                metadata=json.load(f)
            st.metric("Selected model",metadata.get("best_model","Not available"))
            st.caption("Model selection was performed on validation participants. The test metrics below are final held-out estimates.")
        left,right=st.columns(2)
        with left:
            st.subheader("Validation performance")
            if os.path.exists(validation_path):
                st.dataframe(pd.read_csv(validation_path),use_container_width=True,hide_index=True)
        with right:
            st.subheader("Held-out test performance")
            st.dataframe(pd.read_csv(test_path),use_container_width=True,hide_index=True)
        st.caption("Participants are separated between fit, validation and test partitions. Performance estimates depend on dataset size and representativeness.")
        figures=os.path.join(MODEL_DIR,"figures")
        feature_csv=os.path.join(MODEL_DIR,"features.csv")
        corr=os.path.join(figures,"feature_correlation_heatmap.png")
        if not os.path.exists(corr) and os.path.exists(feature_csv):
            save_feature_correlation_heatmap(pd.read_csv(feature_csv),corr)
        st.subheader("Research figures")
        specs=[
            ("class_distribution.png","Dataset class distribution"),
            ("model_comparison.png","Held-out model comparison"),
            ("confusion_matrix.png","Selected model confusion matrix"),
            ("roc_curve.png","Selected model ROC curve"),
            ("precision_recall_curve.png","Selected model precision–recall curve"),
            ("score_distribution.png","Held-out score distribution"),
            ("feature_importance.png","Handcrafted feature importance (when applicable)"),
            ("feature_correlation_heatmap.png","Feature correlation heatmap")
        ]
        for filename,title in specs:
            path=os.path.join(figures,filename)
            if os.path.exists(path):
                st.markdown("#### "+title)
                st.image(path,use_container_width=True)
                with open(path,"rb") as f:
                    st.download_button("Download "+filename,f,file_name=filename,
                                       mime="image/png",key="download_"+filename)
    else:
        st.info("Train the models to populate validation metrics, held-out test metrics and research figures.")
