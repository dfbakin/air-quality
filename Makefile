.PHONY: up down logs ps test ingest train predict seed seed-snapshot psql clean

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f

ps:
	docker compose ps

test:
	docker compose run --rm --build --no-deps bootstrap pytest

ingest:
	docker compose run --rm --build bootstrap airquality ingest

train:
	docker compose run --rm --build bootstrap airquality train

predict:
	docker compose run --rm --build bootstrap airquality predict

seed:
	docker compose run --rm --build bootstrap airquality seed

seed-snapshot:
	docker compose run --rm --build --user "$$(id -u):0" -v "$(CURDIR)/seed:/app/seed" bootstrap airquality save-seed

psql:
	docker compose exec postgres psql -U airquality -d airquality

clean:
	docker compose down -v
