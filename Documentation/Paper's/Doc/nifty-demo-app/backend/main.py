from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
import asyncio
from scraper import get_nifty_data
import auth

app = FastAPI(title="NIFTY 50 Educational API")

# CORS Setup
origins = [
    "http://localhost:5173", # Vite default
    "http://127.0.0.1:5173",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Auth Models
class Token(BaseModel):
    access_token: str
    token_type: str

class User(BaseModel):
    username: str
    email: str | None = None
    disabled: bool | None = None

class LoginRequest(BaseModel):
    email: str
    password: str

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="token")

async def get_current_user(token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = auth.jwt.decode(token, auth.SECRET_KEY, algorithms=[auth.ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
    except auth.JWTError:
        raise credentials_exception
    user = auth.get_user(auth.FAKE_USERS_DB, email)
    if user is None:
        raise credentials_exception
    return user

# Background Task for Periodic Scraping
async def periodic_scrape():
    while True:
        try:
            get_nifty_data()
            print("Background task: Refreshed NIFTY data cache")
        except Exception as e:
            print(f"Background task error: {e}")
        await asyncio.sleep(180) # 3 minutes

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(periodic_scrape())

# Endpoints
@app.post("/api/login", response_model=Token)
async def login(form_data: LoginRequest):
    user = auth.get_user(auth.FAKE_USERS_DB, form_data.email)
    if not user or not auth.verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = auth.timedelta(minutes=auth.ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = auth.create_access_token(
        data={"sub": user["email"]}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/api/nifty50")
async def read_nifty_data(current_user: User = Depends(get_current_user)):
    data = get_nifty_data()
    return data

@app.get("/")
def read_root():
    return {"message": "Welcome to NIFTY 50 Educational API. Docs at /docs"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
