from fastapi import FastAPI
from api.routes import search, recommend

app = FastAPI()

# Register routers
app.include_router(search.router)
app.include_router(recommend.router)
