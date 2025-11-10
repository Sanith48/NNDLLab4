"""
Simple Streamlit app to demo the Intel CNN classifier.

Usage (from the workspace root or the lab4 folder):
    pip install streamlit tensorflow pillow
    streamlit run lab4/streamlit_app.py

The app looks for a saved Keras model in the lab4 folder (intel_cnn_best.h5 or intel_cnn_final.h5).
It allows uploading an image or choosing a sample from the prediction folder and displays top-k predictions.
"""
from pathlib import Path
import streamlit as st
import numpy as np
from PIL import Image

# Lazy imports for ML and plotting
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.utils import image_dataset_from_directory
except Exception:
    tf = None
    load_model = None
    image_dataset_from_directory = None

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except Exception:
    plt = None
    sns = None

try:
    from sklearn.metrics import confusion_matrix, classification_report
except Exception:
    confusion_matrix = None
    classification_report = None

try:
    import pandas as pd
except Exception:
    pd = None

BASE = Path(__file__).resolve().parent
MODEL_CANDIDATES = [BASE / 'intel_cnn_best.h5', BASE / 'intel_cnn_final.h5', BASE / 'intel_cnn.h5']

CLASS_NAMES = ['buildings','forest','glacier','mountain','sea','street']
IMG_SIZE = 150


def find_model():
    for p in MODEL_CANDIDATES:
        if p.exists():
            return p
    return None


def load_prediction_image(img_path):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    # Return image array in 0-255 uint8 so we can apply model-appropriate preprocessing later
    arr = np.array(img, dtype='uint8')
    return img, arr


def model_has_rescaling(model):
    # heuristics: check for a Rescaling layer in the model
    try:
        for layer in model.layers:
            cls_name = layer.__class__.__name__
            if cls_name.lower() == 'rescaling' or 'rescaling' in getattr(layer, 'name', '').lower():
                return True
    except Exception:
        pass
    return False


def preprocess_for_model(arr, model):
    # arr is HxWx3 uint8 (0-255) or float; convert to float32 and normalize only if model lacks rescaling
    arr = np.array(arr)
    if arr.dtype == np.uint8:
        if model_has_rescaling(model):
            return arr.astype('float32')
        else:
            return (arr.astype('float32') / 255.0)
    else:
        # already float
        if model_has_rescaling(model):
            # assume current floats are 0-1 -> convert back to 0-255
            return (arr * 255.0).astype('float32')
        else:
            return arr.astype('float32')


def predict_array(model, arr, top_k=3):
    x = preprocess_for_model(arr, model)
    x = np.expand_dims(x, axis=0)
    preds = model.predict(x)[0]
    # get top k
    top_idx = preds.argsort()[::-1][:top_k]
    return [(CLASS_NAMES[i], float(preds[i])) for i in top_idx]


def list_prediction_samples():
    # Look for seg_pred/seg_pred or seg_pred
    cand1 = BASE / 'seg_pred' / 'seg_pred'
    cand2 = BASE / 'seg_pred'
    folder = cand1 if cand1.exists() else (cand2 if cand2.exists() else None)
    if folder is None:
        return []
    exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    files = []
    for e in exts:
        files.extend(sorted(folder.glob(e)))
    return files


def main():
    st.title('Intel Image Classifier — Demo')
    st.write('Upload an image or pick a sample to see model predictions.')

    model_path = find_model()
    if model_path is None:
        st.warning('No model file found in the lab4 folder. Please run the notebook and save the model as `intel_cnn_best.h5` or `intel_cnn_final.h5`.')
        st.stop()

    st.sidebar.markdown('Model:')
    st.sidebar.write(str(model_path.name))

    if load_model is None:
        st.error('TensorFlow not available in this environment. Install tensorflow to run the demo.')
        st.stop()

    # Load model (cached)
    @st.cache_resource
    def _load(mpath):
        return load_model(str(mpath))

    model = _load(model_path)

    # UI: upload or sample
    col1, col2 = st.columns([1, 1])
    with col1:
        uploaded = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png', 'bmp'])
    with col2:
        samples = list_prediction_samples()
        sample_choice = None
        if samples:
            sample_names = [p.name for p in samples]
            choice = st.selectbox('Or pick a sample', ['-- select --'] + sample_names)
            if choice and choice != '-- select --':
                sample_choice = samples[sample_names.index(choice)]

    selected_image = None
    if uploaded is not None:
        # Load from upload
        img = Image.open(uploaded).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        arr = np.array(img, dtype='uint8')
        selected_image = (img, arr, 'uploaded')
    elif sample_choice is not None:
        img, arr = load_prediction_image(sample_choice)
        selected_image = (img, arr, str(sample_choice.name))

    if selected_image is not None:
        img, arr, source = selected_image
        st.image(img, caption=f'Selected: {source}', use_column_width=True)
        # require an explicit prediction click to avoid accidental runs
        if st.button('Predict'):
            with st.spinner('Predicting...'):
                preds = predict_array(model, arr, top_k=3)
            st.subheader('Top predictions')
            for label, prob in preds:
                st.write(f'{label}: {prob:.3f}')

            # bar chart
            labels = [p[0] for p in preds]
            probs = [p[1] for p in preds]
            st.bar_chart({'probability': probs}, height=200)
        else:
            st.info('Image loaded. Click the Predict button to run the model.')

    else:
        st.info('No image selected. Upload an image or pick one of the sample images from the prediction folder.')

    # Sidebar: evaluation controls
    st.sidebar.markdown('### Evaluation')
    eval_button = st.sidebar.button('Evaluate on test set')
    download_preds = st.sidebar.checkbox('Offer CSV of test predictions')

    # When evaluation requested, load test dataset and compute confusion matrix + report
    if eval_button:
        if image_dataset_from_directory is None or confusion_matrix is None:
            st.error('Required libraries for evaluation are missing (TensorFlow / sklearn). Install them to use this feature.')
        else:
            # locate test folder
            cand1 = BASE / 'seg_test' / 'seg_test'
            cand2 = BASE / 'seg_test'
            test_folder = cand1 if cand1.exists() else (cand2 if cand2.exists() else None)
            if test_folder is None:
                st.error('No test dataset folder found (`seg_test/seg_test` or `seg_test`). Please place the test images accordingly.')
            else:
                with st.spinner('Creating dataset and running evaluation...'):
                    test_ds = image_dataset_from_directory(
                        test_folder,
                        labels='inferred',
                        label_mode='int',
                        image_size=(IMG_SIZE, IMG_SIZE),
                        batch_size=32,
                        shuffle=False)
                    if tf is not None:
                        test_ds = test_ds.prefetch(tf.data.AUTOTUNE)
                    # gather ground truth and predictions
                    y_true = np.concatenate([y.numpy() for x, y in test_ds], axis=0)
                    y_probs = model.predict(test_ds, verbose=0)
                    y_pred = np.argmax(y_probs, axis=1)

                    # confusion matrix and report
                    cm = confusion_matrix(y_true, y_pred)
                    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)

                    st.header('Test set evaluation')
                    st.subheader('Confusion matrix')
                    if plt is not None and sns is not None:
                        fig, ax = plt.subplots(figsize=(8,6))
                        sns.heatmap(cm, annot=True, fmt='d', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cmap='Blues', ax=ax)
                        ax.set_xlabel('Predicted')
                        ax.set_ylabel('True')
                        st.pyplot(fig)
                    else:
                        st.text(str(cm))

                    st.subheader('Classification report')
                    st.text(report)

                    if download_preds and pd is not None:
                        df = pd.DataFrame(y_probs, columns=CLASS_NAMES)
                        df['y_true'] = y_true
                        df['y_pred'] = y_pred
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button('Download predictions CSV', data=csv, file_name='test_predictions.csv', mime='text/csv')

    st.markdown('---')
    st.markdown('Run this app with:')
    st.code('streamlit run lab4/streamlit_app.py')


if __name__ == '__main__':
    main()
