#!/usr/bin/env python3
"""
Migration script to fix ChromaDB configuration compatibility issue.
This script adds the missing '_type' field to collection configurations
that were created with older ChromaDB versions.

This is a data-preserving fix - it only updates the configuration metadata
in the SQLite database without touching the actual vectors and documents.
"""

import argparse
import sqlite3
import json
import os
import sys


def migrate_chroma_configuration(persist_directory: str, verbose: bool = True) -> bool:
    """
    Migration function to fix the '_type' KeyError in ChromaDB collection configurations.

    This is a data-preserving fix - it only updates the configuration metadata
    in the SQLite database without touching the actual vectors and documents.

    This handles the case where older versions of ChromaDB stored collection
    configurations without the '_type' field, which newer versions expect.

    Args:
        persist_directory: Path to the ChromaDB persistence directory
        verbose: Whether to print progress messages

    Returns:
        True if migration was successful or no migration needed, False otherwise
    """
    db_path = os.path.join(persist_directory, "chroma.sqlite3")

    if not os.path.exists(db_path):
        if verbose:
            print(f"Database not found at {db_path}")
        return True  # No database to migrate

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    try:
        # Get all collections
        cursor.execute('SELECT id, name, config_json_str FROM collections')
        collections = cursor.fetchall()

        migrated_count = 0
        for collection_id, name, config_json_str in collections:
            try:
                config = json.loads(config_json_str)
            except json.JSONDecodeError:
                config = {}

            # Check if '_type' is missing
            if '_type' not in config:
                if verbose:
                    print(f"Migrating collection '{name}' configuration...")

                # Build proper configuration with defaults
                # This matches the CollectionConfigurationInternal structure
                new_config = {
                    "_type": "CollectionConfigurationInternal",
                    "hnsw_configuration": {
                        "_type": "HNSWConfigurationInternal",
                        "space": "l2",
                        "ef_construction": 100,
                        "ef_search": 100,
                        "M": 16,
                        "num_threads": 20,
                        "batch_size": 100,
                        "sync_threshold": 1000,
                        "resize_factor": 1.2
                    }
                }

                # Update the configuration in the database
                cursor.execute(
                    'UPDATE collections SET config_json_str = ? WHERE id = ?',
                    (json.dumps(new_config), collection_id)
                )
                migrated_count += 1

        conn.commit()

        if migrated_count > 0:
            print(f"Successfully migrated {migrated_count} collection configuration(s)")
        else:
            print("No collections needed migration")

        return True

    except Exception as e:
        conn.rollback()
        print(f"Migration failed: {e}")
        return False
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Migrate ChromaDB collection configurations for version compatibility"
    )
    parser.add_argument(
        "persist_directory",
        nargs="?",
        default="chroma_db",
        help="Path to the ChromaDB persistence directory (default: chroma_db)"
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress progress messages"
    )

    args = parser.parse_args()

    success = migrate_chroma_configuration(
        args.persist_directory,
        verbose=not args.quiet
    )
    sys.exit(0 if success else 1)