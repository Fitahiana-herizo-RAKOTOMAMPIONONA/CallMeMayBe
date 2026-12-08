
def consolelog(index: int, result: FunctionCallResult) -> None:
    """Print a formatted function call result to stdout."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    json_output = result.model_dump_json(indent=4)
    header = f"--- Result #{index} [{timestamp}] ---"
    print(header)
    print(json_output)
    print("-" * len(header))