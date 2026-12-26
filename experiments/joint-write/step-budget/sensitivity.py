"""Two more paired rounds without the historical 512 default."""
from extract import sensitivity
import aggregate

if __name__ == "__main__":
    aggregate.aggregate_plan.runs = sensitivity
    aggregate.main()
