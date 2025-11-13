import logging
import os


def setup_logger(log_dir, filename="train.log"):
    logger = logging.getLogger()
    if logger.hasHandlers():
        return logger
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '[%(asctime)s] [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
    )

    # 输出到终端
    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # 输出到文件
    os.makedirs(log_dir, exist_ok=True)
    fh = logging.FileHandler(os.path.join(log_dir, filename))
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger