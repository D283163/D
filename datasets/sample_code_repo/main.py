def parse_input(data):
    if data is None:
        raise ValueError("input data cannot be None")
    return data.strip()


def run_pipeline(data):
    text = parse_input(data)
    return {"result": text}


if __name__ == "__main__":
    print(run_pipeline("demo"))
