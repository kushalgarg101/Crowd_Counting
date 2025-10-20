import logging

def logs(file_name: str):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.DEBUG)

    # Avoid adding handlers multiple times
    if not logger.handlers:
        console_handler = logging.StreamHandler()
        file_handler = logging.FileHandler(file_name, mode="a", encoding="utf-8")
        formatter = logging.Formatter(
            "{asctime} - {levelname} - {message}",
            style="{",
            datefmt="%Y-%m-%d %H:%M"
        )

        console_handler.setFormatter(formatter)
        console_handler.setLevel(logging.DEBUG)
        file_handler.setLevel(logging.DEBUG)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger