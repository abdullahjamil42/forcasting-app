def normalize_data(data):
    return (data - data.min()) / (data.max() - data.min())

def clean_data(data):
    return data.dropna()

def feature_extraction(data):
    # Example feature extraction logic
    data['returns'] = data['close'].pct_change()
    return data

def preprocess_data(data):
    data = clean_data(data)
    data = feature_extraction(data)
    data = normalize_data(data)
    return data