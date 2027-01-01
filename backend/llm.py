import json
import math
import time
import torch

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from transformers import AutoTokenizer, AutoModelForCausalLM

from database import SessionLocal, LLMRunResult, Product
from auth import admin_only, customer_only


router = APIRouter(prefix="/llm", tags=["LLM"])

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

device = "cuda" if torch.cuda.is_available() else "cpu"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    attn_implementation="eager",
    torch_dtype=torch.float32
).to(device)

model.eval()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class LLMInput(BaseModel):
    product_id: int
    input_text: str


# ADMIN - RUN LLM
@router.post("/run")
def run_llm(
    data: LLMInput,
    db: Session = Depends(get_db),
    admin=Depends(admin_only)
):

    try:
        start = time.time()

        product = db.query(Product).filter(
            Product.id == data.product_id
        ).first()

        if not product:
            raise HTTPException(
                status_code=404,
                detail="Product not found"
            )

        text = data.input_text

        # 1. TOKENIZATION
        inputs = tokenizer(
            text,
            return_tensors="pt"
        ).to(device)

        token_count = inputs["input_ids"].shape[1]

        # 2. SELF ATTENTION
        with torch.no_grad():

            outputs = model(
                **inputs,
                output_attentions=True,
                use_cache=True
            )

        attention = outputs.attentions[-1]

        attention_score = attention.mean().item()

        # 3. MODEL WEIGHTS
        parameters = sum(
            p.numel() for p in model.parameters()
        )

        # 4. KV CACHE
        kv_cache = outputs.past_key_values

        kv_layers = len(kv_cache) if kv_cache else 0

        # 5. PERPLEXITY
        with torch.no_grad():

            loss_output = model(
                **inputs,
                labels=inputs["input_ids"]
            )

            loss = loss_output.loss.item()

            perplexity = math.exp(min(loss, 20))

        execution_time = time.time() - start

        results = {
            "tokenization": {
                "token_count": token_count
            },

            "self_attention": {
                "attention_score": attention_score
            },

            "model_weights": {
                "parameters": parameters
            },

            "kv_cache": {
                "created": kv_cache is not None,
                "layers": kv_layers
            },

            "perplexity": {
                "loss": loss,
                "score": perplexity
            },

            "execution_time": execution_time
        }

        record = LLMRunResult(
            product_id=product.id,
            product_name=product.name,
            model_name=MODEL_NAME,
            input_text=text,
            answer="LLM skills analysis completed",
            results=json.dumps(results)
        )

        db.add(record)
        db.commit()
        db.refresh(record)

        return {
            "message": "LLM executed successfully",
            "training_id": record.id,
            "product_name": product.name,
            "model_name": MODEL_NAME,
            "results": results
        }

    except HTTPException:
        db.rollback()
        raise

    except Exception as e:
        db.rollback()
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ADMIN - VIEW RESULTS
@router.get("/admin/results")
def admin_results(
    db: Session = Depends(get_db),
    admin=Depends(admin_only)
):

    records = db.query(LLMRunResult).all()

    return [
        {
            "id": r.id,
            "product_id": r.product_id,
            "product_name": r.product_name,
            "model_name": r.model_name,
            "input_text": r.input_text,
            "answer": r.answer,
            "results": json.loads(r.results)
        }
        for r in records
    ]


# CUSTOMER - VIEW RESULTS
@router.get("/customer/results")
def customer_results(
    db: Session = Depends(get_db),
    customer=Depends(customer_only)
):

    records = db.query(LLMRunResult).all()

    return [
        {
            "id": r.id,
            "product_id": r.product_id,
            "product_name": r.product_name,
            "model_name": r.model_name,
            "input_text": r.input_text,
            "answer": r.answer,
            "results": json.loads(r.results)
        }
        for r in records
    ]


# ADMIN - DELETE RESULT
@router.delete("/delete/{result_id}")
def delete_result(
    result_id: int,
    db: Session = Depends(get_db),
    admin=Depends(admin_only)
):

    record = db.query(LLMRunResult).filter(
        LLMRunResult.id == result_id
    ).first()

    if not record:
        raise HTTPException(
            status_code=404,
            detail="Result not found"
        )

    db.delete(record)
    db.commit()

    return {
        "message": "LLM result deleted successfully"
    }