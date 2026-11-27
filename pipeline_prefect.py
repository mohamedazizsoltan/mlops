from prefect import flow, task

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)


# ==========================
# TASKS
# ==========================

@task
def prepare_data_task():
    return prepare_data()


@task
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task
def save_model_task(model):
    save_model(model)


@task
def load_model_task():
    return load_model()


@task
def evaluate_model_task(model, X_test, y_test):
    evaluate_model(model, X_test, y_test)


# ==========================
# FLOWS
# ==========================


@flow(name="prepare")
def prepare_flow():

    X_train, X_test, y_train, y_test = prepare_data_task()

    return X_train, X_test, y_train, y_test



@flow(name="train")
def train_flow():

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(
        X_train,
        y_train
    )

    save_model_task(model)



@flow(name="save")
def save_flow():

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(
        X_train,
        y_train
    )

    save_model_task(model)



@flow(name="evaluate")
def evaluate_flow():

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = load_model_task()

    evaluate_model_task(
        model,
        X_test,
        y_test
    )



@flow(name="all")
def all_flow():

    X_train, X_test, y_train, y_test = prepare_data_task()

    model = train_model_task(
        X_train,
        y_train
    )

    save_model_task(model)

    evaluate_model_task(
        model,
        X_test,
        y_test
    )


# ==========================
# COMMAND LINE
# ==========================

if __name__ == "__main__":

    import argparse


    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--flow",
        choices=[
            "prepare",
            "train",
            "save",
            "evaluate",
            "all"
        ],
        required=True
    )


    args = parser.parse_args()


    if args.flow == "prepare":
        prepare_flow()

    elif args.flow == "train":
        train_flow()

    elif args.flow == "save":
        save_flow()

    elif args.flow == "evaluate":
        evaluate_flow()

    elif args.flow == "all":
        all_flow()