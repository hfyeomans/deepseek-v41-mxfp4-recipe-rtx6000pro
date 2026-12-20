from concurrent.futures import ThreadPoolExecutor


def load_pair(prepare, transfer):
    with ThreadPoolExecutor(max_workers=1) as worker:
        cpu = worker.submit(prepare)
        transfer()
        cpu.result()
