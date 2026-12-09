"""Small file helpers shared by the pipeline modules."""

import os
import time


def replace_with_retry(src, dst, attempts=20, delay=0.25):
    """os.replace, retried for a few seconds.

    On Windows the rename fails with "Access is denied" while another process
    (the API loading the model, an antivirus scan) has the target file open.
    """
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay)
