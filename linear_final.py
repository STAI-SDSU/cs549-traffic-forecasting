import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from starter_code.evaluate_validation import evaluate_predictions

ROOT = Path(__file__).resolve().parent
NEIGHBORS = 12
EPOCH =44
BATCH_SIZE = 1024
LEARNING_RATE = .03
SEED = 0

def load_data(name):
    with np.load(ROOT/"data"/f"{name}.npz", allow_pickle=False) as data:
        return dict(data)

def find_related_sensors(x):
    last = x[:,-1,:].astype(np.float64)
    observed = np.isfinite(last).astype(np.float64)
    last = np.nan_to_num(last,nan=0.0)
    count = np.maximum(observed.T@observed, 1)
    sums = last.T@observed
    covariance = last.T@last-sums*sums.T/count
    variances = (last**2).T@observed - sums**2/count
    denominator = np.sqrt(np.maximum(variances*variances.T, 0))
    correlation= np.divide(covariance, denominator, out=np.full_like(covariance, -np.inf), where = denominator >1e-12)
    np.fill_diagonal(correlation,-np.inf)
    return np.argsort(-correlation, axis=1)[:, :NEIGHBORS]

def make_features(x, sensor, neighbors):
    own = np.nan_to_num(x[:,:,sensor],nan=0.0)
    nearby = x[:,:,neighbors[sensor]]
    available = np.isfinite(nearby).all(axis =1)
    count = available.sum(axis=1)
    total = np.where(available[:,None,:], nearby, 0.0).sum(axis = 2)
    average = total/np.maximum(count[:,None],1)
    average = np.where(count[:,None]>0,average,own)
    return np.concatenate((own,average),axis=1).astype(np.float32)

def normalize(features, mean, scale):
    return np.ascontiguousarray(np.column_stack((
        (features - mean) / scale,
        np.ones(len(features), np.float32),
    )))

def fit_models(train, neighbors):
    models = []
    for sensor in range(train["X"].shape[2]):
        valid = train["valid_mask"][:,sensor]
        features = make_features(train["X"],sensor,neighbors)[valid]
        target = np.ascontiguousarray(train["Y"][valid, :, sensor])
        mean = features.mean(axis=0,dtype = np.float64).astype(np.float32)
        scale = features.std(axis=0,dtype = np.float64)
        scale = np.where(scale>1e-6,scale,1.0).astype(np.float32)
        x = normalize(features,mean,scale)

        weights = np.linalg.lstsq(x.astype(float),target.astype(float), rcond = None)[0].astype(np.float32)
        rng = np.random.default_rng(SEED+sensor)
        first = np.zeros_like(weights)
        second = np.zeros_like(weights)
        step = 0
        for epoch in range(EPOCH):
            order = rng.permutation(len(x))
            for start in range(0, len(x), BATCH_SIZE):
                rows = order[start:start+BATCH_SIZE]
                batch = x[rows]
                error = batch@weights-target[rows]
                gradient = batch.T @ np.sign(error)/error.size

                step +=1
                first *=.9
                first+=.1*gradient
                second*=.999
                second+=.001*gradient**2
                weights-= LEARNING_RATE*(first/(1-.9**step))/(np.sqrt(second/(1-.999**step))+1e-8)

        models.append((weights,mean, scale))
        if (sensor+1)%25 == 0 or sensor+1 ==train["X"].shape[2]:
            print(f"trained {sensor +1}/{train['X'].shape[2]} sensors", flush=True)
    return models

def predict(models, data, neighbors):
        x = data["X"]
        predictions = np.empty((len(x),12,x.shape[2]),dtype=np.float32)
        for sensor, (weights,mean,scale) in enumerate(models):
            features = make_features(x,sensor,neighbors)
            predictions[:,:,sensor] = normalize(features,mean,scale)@weights
        if not np.isfinite(predictions).all():
            raise ValueError("predictions contian missing or infinate values.")
        return predictions

def main():
        train = load_data("train")
        val = load_data("validation")
        if not np.array_equal(train["sensor_ids"], val["sensor_ids"]):
            raise ValueError("training and validation sensors differ")

        neighbors = find_related_sensors(train["X"])
        models = fit_models(train,neighbors)
        predictions = predict(models, val, neighbors)
        print("\nlinear regresiion with related sensor histories:")
        evaluate_predictions(predictions)

        for step in range(12):
            valid = val["valid_mask"]
            error = predictions[:,step,:][valid]-val["Y"][:,step,:][valid]
            print(f"{(step + 1) * 5:2d} minutes: {np.abs(error).mean():.4f}")

        output_dir = ROOT/"local_outputs"/"linear_final"
        output_dir.mkdir(parents=True, exist_ok=True)
        np.save(output_dir/"validation_predictions.npy", predictions)

        if"--submission" in sys.argv:
            from starter_code.create_submission import build_submission
            test = load_data("test_features")
            if not np.array_equal(train["sensor_ids"],test["sensor_ids"]):
                raise ValueError("training adn test orders are differnt")
            test_predictions = predict(models, test, neighbors)
            build_submission(test_predictions,out_path=output_dir/"submission.csv")

if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
    

    

