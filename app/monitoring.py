import time
from threading import Lock


class RequestMetrics:
    def __init__(self) -> None:
        self.request_count = 0
        self.successful_predictions = 0
        self.failed_predictions = 0
        self.total_latency_seconds = 0.0
        self._lock = Lock()

    def begin_request(self) -> float:
        with self._lock:
            self.request_count += 1
        return time.perf_counter()

    def record_success(self, start_time: float) -> None:
        with self._lock:
            self.successful_predictions += 1
            self.total_latency_seconds += time.perf_counter() - start_time

    def record_failure(self, start_time: float) -> None:
        with self._lock:
            self.failed_predictions += 1
            self.total_latency_seconds += time.perf_counter() - start_time

    def prometheus_text(self, model_version: str) -> str:
        with self._lock:
            average = (
                self.total_latency_seconds / self.request_count
                if self.request_count else 0.0
            )
            return "\n".join([
                "# HELP titanic_request_count Total prediction requests.",
                "# TYPE titanic_request_count counter",
                f'titanic_request_count{{model_version="{model_version}"}} {self.request_count}',
                "# HELP titanic_successful_predictions Successful predictions.",
                "# TYPE titanic_successful_predictions counter",
                f'titanic_successful_predictions{{model_version="{model_version}"}} {self.successful_predictions}',
                "# HELP titanic_failed_predictions Failed predictions.",
                "# TYPE titanic_failed_predictions counter",
                f'titanic_failed_predictions{{model_version="{model_version}"}} {self.failed_predictions}',
                "# HELP titanic_request_latency_seconds_average Average request latency.",
                "# TYPE titanic_request_latency_seconds_average gauge",
                f'titanic_request_latency_seconds_average{{model_version="{model_version}"}} {average:.6f}',
                "",
            ])
