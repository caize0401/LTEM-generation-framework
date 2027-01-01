"""Logging helpers for classification training. No visualization."""
import os
import time


class LossLogger:
    def __init__(self, log_path):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write('================ Training Loss (%s) ================\n' %
                    time.strftime('%Y-%m-%d %H:%M:%S'))

    def log(self, message, also_print=True):
        if also_print:
            print(message)
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(message + '\n')
