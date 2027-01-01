import json
import numpy as np

from fastapi import APIRouter, Depends, HTTPException
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import StandardScaler

from database import SessionLocal, Product, Order, MLResult
from auth import admin_only, customer_only

router = APIRouter(prefix="/ml", tags=["ML"])


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# TRAIN ML MODELS
def train_ml(product, records):

    if len(records) < 5:
        raise HTTPException(400, "Minimum 5 orders required")

    X = np.array([
        [r.quantity, r.total_price / r.quantity]
        for r in records
    ], dtype=float)

    y = np.array([r.total_price for r in records])

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 1. Linear Regression
    linear = LinearRegression()
    linear.fit(X, y)
    predictions = linear.predict(X)

    # 2. MSE
    mse = mean_squared_error(y, predictions)

    # 3. Gradient Descent
    weights = np.zeros(X.shape[1] + 1)
    Xg = np.column_stack([np.ones(len(X)), X])

    for _ in range(1000):
        error = Xg @ weights - (y - y.mean()) / y.std()
        weights -= 0.01 * (Xg.T @ error) / len(y)

    # 4. Logistic Regression
    labels = (y >= np.median(y)).astype(int)

    logistic = LogisticRegression(class_weight="balanced")
    logistic.fit(X, labels)

    probabilities = logistic.predict_proba(X)[:, 1]

    # 5. Sigmoid
    sigmoid = 1 / (1 + np.exp(-logistic.decision_function(X)))

    # 6. Cross Entropy
    from sklearn.metrics import log_loss
    cross_entropy = log_loss(labels, probabilities)

    # 7. Accuracy
    predicted = (probabilities >= 0.5).astype(int)
    accuracy = accuracy_score(labels, predicted)

    # 8. Precision
    from sklearn.metrics import precision_score
    precision = precision_score(labels, predicted, zero_division=0)

    # 9. Recall
    from sklearn.metrics import recall_score
    recall = recall_score(labels, predicted, zero_division=0)

    # 10. F1 Score
    from sklearn.metrics import f1_score
    f1 = f1_score(labels, predicted, zero_division=0)

    return {
        "product_name": product.name,
        "total_records": len(records),
        "linear_regression": predictions.tolist(),
        "mse": float(mse),
        "gradient_descent": weights.tolist(),
        "logistic_regression": logistic.coef_.tolist(),
        "sigmoid": sigmoid.tolist(),
        "cross_entropy": float(cross_entropy),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1)
    }


# ADMIN TRAIN
@router.post("/train/{product_id}")
def train(
    product_id: int,
    db=Depends(get_db),
    admin=Depends(admin_only)
):

    product = db.query(Product).filter(
        Product.id == product_id
    ).first()

    if not product:
        raise HTTPException(404, "Product not found")

    records = db.query(Order).filter(
        Order.product_id == product_id,
        Order.quantity > 0,
        Order.total_price.isnot(None)
    ).all()

    result = train_ml(product, records)

    new_result = MLResult(
        product_id=product_id,
        total_records=len(records),
        results=json.dumps(result)
    )

    db.add(new_result)
    db.commit()
    db.refresh(new_result)

    return {
        "message": "ML Training Successful",
        "training_id": new_result.id,
        "skills_completed": 10,
        "results": result
    }


# ADMIN VIEW
@router.get("/admin/results")
def admin_results(
    db=Depends(get_db),
    admin=Depends(admin_only)
):
    return db.query(MLResult).all()


# CUSTOMER VIEW
@router.get("/customer/results")
def customer_results(
    db=Depends(get_db),
    customer=Depends(customer_only)
):
    return db.query(MLResult).all()


# ADMIN DELETE
@router.delete("/delete/{training_id}")
def delete_result(
    training_id: int,
    db=Depends(get_db),
    admin=Depends(admin_only)
):

    result = db.query(MLResult).filter(
        MLResult.id == training_id
    ).first()

    if not result:
        raise HTTPException(404, "Result not found")

    db.delete(result)
    db.commit()

    return {"message": "ML Result Deleted"}