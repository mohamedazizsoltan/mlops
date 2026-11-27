import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--action",
        choices=["prepare", "train", "evaluate", "all"],
        required=True,
    )

    args = parser.parse_args()

    if args.action == "prepare":
        prepare_data()

    elif args.action == "train":
        X_train, X_test, y_train, y_test = prepare_data()
        model = train_model(X_train, y_train)
        save_model(model)

    elif args.action == "evaluate":
        X_train, X_test, y_train, y_test = prepare_data()
        model = load_model()
        evaluate_model(model, X_test, y_test)

    elif args.action == "all":
        X_train, X_test, y_train, y_test = prepare_data()
        model = train_model(X_train, y_train)
        save_model(model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()