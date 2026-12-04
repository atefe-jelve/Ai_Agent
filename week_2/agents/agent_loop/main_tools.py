
from tool_calling import run_tool_calling


response = run_tool_calling(
    "What is the status of order 123?"
)

print(response)
