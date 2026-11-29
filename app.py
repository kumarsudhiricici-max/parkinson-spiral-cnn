import os,sys,zipfile,tempfile,shutil,json
import streamlit as st
import pandas as pd, numpy as np, cv2, joblib
sys.path.insert(0,os.path.join(os.path.dirname(__file__),"src"))
from research_train import train,save_feature_correlation_heatmap
from features import extract_features,FEATURE_NAMES

st.set_page_config(page_title="Research Spiral Analysis",page_icon="🌀",layout="wide")

MODEL_DIR="models"

@st.cache_resource
def load_cnn_model(path, modified_time):
    import tensorflow as tf
    return tf.keras.models.load_model(path)

st.title("🌀 Parkinson's Spiral Analysis")
st.caption("Research prototype • subject-level evaluation • calibrated interpretation framework")

tabs=st.tabs(["🚀 Train Model","🔍 Analyze Spiral","📊 Research Results"])

with tabs[0]:
    st.subheader("Train from your dataset")
    st.info("Expected ZIP structure: control/ and parkinson/ folders. For scientific validity, filenames should identify the participant/subject consistently.")
    z=st.file_uploader("Upload dataset ZIP",type=["zip"],key="dataset")
    if z and st.button("🚀 Train Model",type="primary"):
        with st.spinner("Extracting images, engineering features and training ML + CNN models..."):
            tmp=tempfile.mkdtemp()
            try:
                zp=os.path.join(tmp,"dataset.zip")
                with open(zp,"wb") as f:
                    f.write(z.getbuffer())
                extract=os.path.join(tmp,"data")
                with zipfile.ZipFile(zp) as zz:
                    zz.extractall(extract)
                candidates=[]
                for r,d,f in os.walk(extract):
                    if os.path.isdir(os.path.join(r,"control")) and os.path.isdir(os.path.join(r,"parkinson")):
                        candidates.append(r)
                if not candidates:
                    raise ValueError("ZIP must contain control/ and parkinson/ folders.")
                data_root=candidates[0]
                df,res,meta,bad=train(data_root,MODEL_DIR)
                load_cnn_model.clear()
                st.success("Training completed.")
                st.write(f"Images: {len(df)} • Subjects: {df.subject.nunique()}")
                st.dataframe(res,use_container_width=True)
                st.subheader("Held-out ROC-AUC 95% bootstrap interval")
                lo,hi=meta["roc_auc_95ci"]
                st.metric("Best model by held-out ROC-AUC",meta["best_model"])
                st.write(f"ROC-AUC 95% CI: **{lo:.3f} – {hi:.3f}**")
                st.caption("The held-out test set is for final evaluation only. Do not use this result to tune the model.")
                if bad:
                    st.warning(f"{len(bad)} images were skipped.")
            finally:
                shutil.rmtree(tmp,ignore_errors=True)

with tabs[1]:
    model_files=[
        ("SVM","svm.joblib"),
        ("Random Forest","random_forest.joblib"),
        ("XGBoost","xgboost.joblib"),
        ("CNN","cnn.keras")
    ]
    available=[
        (name,fn) for name,fn in model_files
        if os.path.exists(os.path.join(MODEL_DIR,fn))
    ]
    if not available:
        st.warning("Train a model first.")
    else:
        up=st.file_uploader("Upload a spiral drawing",type=["png","jpg","jpeg","bmp","webp"],key="spiral")
        if up:
            arr=np.frombuffer(up.getvalue(),np.uint8)
            img=cv2.imdecode(arr,cv2.IMREAD_COLOR)
            try:
                feat,mask=extract_features(img)
                st.image(cv2.cvtColor(img,cv2.COLOR_BGR2RGB),caption="Input drawing",width=420)
                metadata_path=os.path.join(MODEL_DIR,"metadata.json")
                metadata={}
                if os.path.exists(metadata_path):
                    with open(metadata_path,"r",encoding="utf-8") as f:
                        metadata=json.load(f)
                selected_model=metadata.get("best_model")
                rows=[]
                for model_name,model_file in available:
                    try:
                        if model_file=="cnn.keras":
                            model_path=os.path.join(MODEL_DIR,model_file)
                            model=load_cnn_model(model_path,os.path.getmtime(model_path))
                            gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
                            gray=cv2.resize(gray,(128,128),interpolation=cv2.INTER_AREA)
                            cnn_input=(gray.astype("float32")/255.0)[np.newaxis,...,np.newaxis]
                            score=float(model.predict(cnn_input,verbose=0).reshape(-1)[0])
                            threshold=float(metadata.get("cnn_threshold",0.5))
                        else:
                            model=joblib.load(os.path.join(MODEL_DIR,model_file))
                            score=float(model.predict_proba(feat.reshape(1,-1))[0,1])
                            threshold=float(metadata.get("thresholds",{}).get(model_name,0.5))
                        if abs(score-threshold)<=.10:
                            status="Indeterminate"
                        elif score>=threshold:
                            status="Parkinson-side"
                        else:
                            status="Control-side"
                        rows.append({
                            "Model":model_name,
                            "Selected on test ROC-AUC":"Yes" if model_name==selected_model else "",
                            "Prediction":status,
                            "Parkinson-class score":f"{score*100:.1f}%"
                        })
                    except Exception as e:
                        st.error(f"{model_name} prediction failed: {e}")
                if rows:
                    st.subheader("Current image predictions")
                    st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
                    st.caption("The selected model is based on held-out dataset evaluation, not on which model gives the highest score for this individual image.")
                st.info("These are model scores, not clinical probabilities. This application does not diagnose Parkinson's disease. Clinical assessment is required for diagnosis.")
                with st.expander("Technical features"):
                    st.dataframe(pd.DataFrame({"Feature":FEATURE_NAMES,"Value":feat}),use_container_width=True)
            except Exception as e:
                st.error(str(e))

with tabs[2]:
    p=os.path.join(MODEL_DIR,"test_metrics.csv")
    if os.path.exists(p):
        st.subheader("Held-out subject-level test performance")
        metrics_df=pd.read_csv(p)
        st.dataframe(metrics_df,use_container_width=True)
        st.caption("Metrics are calculated on subjects excluded from training. Performance estimates depend on dataset size and representativeness.")
        figdir=os.path.join(MODEL_DIR,"figures")
        correlation_figure=os.path.join(figdir,"feature_correlation_heatmap.png")
        feature_table=os.path.join(MODEL_DIR,"features.csv")
        if not os.path.exists(correlation_figure) and os.path.exists(feature_table):
            save_feature_correlation_heatmap(pd.read_csv(feature_table),correlation_figure)
        st.subheader("Research figures")
        figure_specs=[
            ("class_distribution.png","1. Dataset class distribution"),
            ("model_comparison.png","2. Model performance comparison"),
            ("confusion_matrix.png","3. Confusion matrix"),
            ("roc_curve.png","4. Receiver operating characteristic (ROC)"),
            ("precision_recall_curve.png","5. Precision–recall curve"),
            ("score_distribution.png","6. Held-out score distribution"),
            ("feature_importance.png","7. Feature importance"),
            ("feature_correlation_heatmap.png","8. Feature correlation heatmap")
        ]
        for fn,title in figure_specs:
            fp=os.path.join(figdir,fn)
            if os.path.exists(fp):
                st.markdown(f"#### {title}")
                st.image(fp,use_container_width=True)
                with open(fp,"rb") as f:
                    st.download_button(f"Download {fn}",f,file_name=fn,mime="image/png",key="dl_"+fn)
    else:
        st.info("Train a model to populate research metrics and figures.")
