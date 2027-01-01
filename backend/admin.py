import os
import smtplib

from email.message import EmailMessage
from dotenv import load_dotenv

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from database import get_db, Product, Cart, Order, User
from auth import admin_only

load_dotenv()

router = APIRouter(prefix="/admin", tags=["Admin"])


# EMAIL NOTIFICATION
def send_email(to_email, subject, body):

    email_address = os.getenv("EMAIL_ADDRESS")
    email_password = os.getenv("EMAIL_PASSWORD")

    if not to_email:
        print("Email address not found")
        return False

    if not email_address or not email_password:
        print("Email configuration missing")
        return False

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = email_address
    msg["To"] = to_email
    msg.set_content(body)

    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(email_address, email_password)
            server.send_message(msg)

        print("Email Sent Successfully:", to_email)
        return True

    except Exception as e:
        print("Email Error:", e)
        return False


# PRODUCT INPUT
class ProductData(BaseModel):
    name: str
    description: str
    price: float
    quantity: int = Field(default=10, ge=1)


class StockData(BaseModel):
    quantity: int = Field(ge=1)


# ADD PRODUCT
@router.post("/products")
def add_product(
    data: ProductData,
    db: Session = Depends(get_db),
    user=Depends(admin_only)
):
    product = Product(
        name=data.name,
        description=data.description,
        price=data.price,
        quantity=data.quantity
    )

    db.add(product)
    db.commit()
    db.refresh(product)

    send_email(
        user.email,
        "Product Added",
        f"Product: {product.name}\n"
        f"Quantity: {product.quantity}"
    )

    return {
        "message": "Product Added Successfully",
        "product": product.name
    }


# VIEW PRODUCTS
@router.get("/products")
def view_products(
    db: Session = Depends(get_db),
    user=Depends(admin_only)
):
    return db.query(Product).all()


# UPDATE STOCK
@router.put("/products/{product_id}/stock")
def update_stock(
    product_id: int,
    data: StockData,
    db: Session = Depends(get_db),
    user=Depends(admin_only)
):
    product = db.query(Product).filter(
        Product.id == product_id
    ).first()

    if not product:
        raise HTTPException(404, "Product Not Found")

    product.quantity = data.quantity
    db.commit()

    send_email(
        user.email,
        "Stock Updated",
        f"Product: {product.name}\n"
        f"Quantity: {product.quantity}"
    )

    return {"message": "Stock Updated Successfully"}


# DELETE PRODUCT
@router.delete("/products/{product_id}")
def delete_product(
    product_id: int,
    db: Session = Depends(get_db),
    user=Depends(admin_only)
):
    product = db.query(Product).filter(
        Product.id == product_id
    ).first()

    if not product:
        raise HTTPException(404, "Product Not Found")

    if db.query(Cart).filter(
        Cart.product_id == product_id
    ).first():
        raise HTTPException(400, "Product Already in Cart")

    if db.query(Order).filter(
        Order.product_id == product_id
    ).first():
        raise HTTPException(400, "Product Already Ordered")

    name = product.name

    db.delete(product)
    db.commit()

    send_email(
        user.email,
        "Product Deleted",
        f"Product: {name} deleted successfully"
    )

    return {"message": "Product Deleted Successfully"}


# VIEW CARTS
@router.get("/carts")
def view_carts(
    db: Session = Depends(get_db),
    user=Depends(admin_only)
):
    carts = db.query(Cart).all()

    result = []

    for cart in carts:

        product = db.query(Product).filter(
            Product.id == cart.product_id
        ).first()

        customer = db.query(User).filter(
            User.id == cart.user_id
        ).first()

        result.append({
            "cart_id": cart.id,
            "customer_email": customer.email if customer else None,
            "product_name": product.name if product else None,
            "quantity": cart.quantity
        })

    return result


# VIEW ORDERS
@router.get("/orders")
def view_orders(
    db: Session = Depends(get_db),
    user=Depends(admin_only)
):
    return db.query(Order).all()