from pydantic import BaseModel

class FunctionCal(BaseModel):
    prompt :str

class FunctionDef(BaseModel):
    name :str
    description :str
    parameters: dict[str, object]
    returns: dict[str, object] | None = None

