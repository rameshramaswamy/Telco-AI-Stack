from neo4j import GraphDatabase, exceptions
from src.utils.config_loader import load_config
from src.utils.logger import get_logger

logger = get_logger("GraphManager")

class GraphManager:
    def __init__(self):
        config = load_config().knowledge_graph
        try:
            self.driver = GraphDatabase.driver(
                config.uri, 
                auth=(config.user, config.password)
            )
            self.verify_connectivity()
            self.initialize_constraints()
        except Exception as e:
            logger.critical(f"Failed to connect to Neo4j: {e}")
            raise

    def verify_connectivity(self):
        self.driver.verify_connectivity()
        logger.info("Connected to Neo4j Graph.")

    def initialize_constraints(self):
        """
        Enterprise requirement: Enforce unique IDs to prevent data corruption.
        """
        queries = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (t:CellTower) REQUIRE t.id IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (l:Location) REQUIRE l.name IS UNIQUE",
            "CREATE INDEX IF NOT EXISTS FOR (t:CellTower) ON (t.status)"
        ]
        with self.driver.session() as session:
            for q in queries:
                session.run(q)
        logger.info("Graph constraints and indexes verified.")

    def close(self):
        self.driver.close()

    def create_topology_batch(self, topology_data: list):
        """
        Efficient batch write using UNWIND.
        topology_data: List of dicts {'tower_id': 'T1', 'location': 'NY', 'status': 'Active'}
        """
        query = """
        UNWIND $batch AS row
        MERGE (t:CellTower {id: row.tower_id})
        SET t.status = row.status, t.last_updated = timestamp()
        MERGE (l:Location {name: row.location})
        MERGE (t)-[:COVERS]->(l)
        """
        try:
            with self.driver.session() as session:
                session.run(query, batch=topology_data)
            logger.info(f"Graph Batch: Updated {len(topology_data)} nodes.")
        except Exception as e:
            logger.error(f"Graph batch update failed: {e}")