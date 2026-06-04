import arcpy
import pandas as pd
import math
import matplotlib.pyplot as plt


class SmartRaster(arcpy.Raster):

    def __init__(self, raster_path):
        super().__init__(raster_path)
        self.raster_path = raster_path
        self.metadata = self._extract_metadata()

    def _extract_metadata(self):
        desc = arcpy.Describe(self.raster_path)
        extent = desc.extent

        bounds = [[extent.XMin, extent.YMax],
                  [extent.XMax, extent.YMin]]

        y_dim = self.height
        x_dim = self.width
        n_bands = self.bandCount
        pixelType = self.pixelType

        return {
            "bounds": bounds,
            "x_dim": x_dim,
            "y_dim": y_dim,
            "n_bands": n_bands,
            "pixelType": pixelType
        }

    def calculate_ndvi(self, band4_index=4, band3_index=3):
        okay = True

        try:
            nir = arcpy.Raster(f"{self.raster_path}\\Band_{band4_index}")
            red = arcpy.Raster(f"{self.raster_path}\\Band_{band3_index}")
        except Exception as e:
            print(f"Problem getting raster bands: {e}")
            okay = False
            return okay, e

        try:
            ndvi = (nir - red) / (nir + red)
            return okay, ndvi
        except Exception as e:
            print(f"Problem calculating NDVI: {e}")
            okay = False
            return okay, e


class SmartVectorLayer:
    def __init__(self, feature_class_path):
        self.feature_class = feature_class_path

        if not arcpy.Exists(self.feature_class):
            raise FileNotFoundError(f"{self.feature_class} does not exist.")

    def summarize_field(self, field):
        okay = True

        try:
            existing_fields = [f.name for f in arcpy.ListFields(self.feature_class)]
            if field not in existing_fields:
                okay = False
                print(f"The field {field} is not in list of possible fields")
                return False, None
        except Exception as e:
            print(f"Problem checking the fields: {e}")

        try:
            with arcpy.da.SearchCursor(self.feature_class, [field]) as cursor:
                vals = [row[0] for row in cursor if row[0] is not None and not math.isnan(row[0])]
            mean = sum(vals) / len(vals)
            return okay, mean
        except Exception as e:
            print(f"Problem calculating mean: {e}")
            okay = False
            return okay, None

    def zonal_stats_to_field(self, raster_path, statistic_type="MEAN", output_field="ZonalStat"):
        okay = True

        existing_fields = [f.name for f in arcpy.ListFields(self.feature_class)]
        if output_field not in existing_fields:
            arcpy.management.AddField(self.feature_class, output_field, "DOUBLE")
        else:
            print(f"{output_field} already exists.")

        temp_table = "in_memory\\temp_zonal_stats"
        if arcpy.Exists(temp_table):
            arcpy.management.Delete(temp_table)

        try:
            arcpy.sa.ZonalStatisticsAsTable(
                self.feature_class,
                "OBJECTID",
                raster_path,
                temp_table,
                "DATA",
                statistic_type
            )
        except Exception as e:
            print(f"Problem calculating zonal stats: {e}")
            okay = False
            return okay

        zonal_results = {}

        try:
            table_count = 0
            with arcpy.da.SearchCursor(temp_table, ["OBJECTID_1", statistic_type]) as cursor:
                for row in cursor:
                    zonal_results[row[0]] = row[1]
                    table_count += 1
            print(f"Processed {table_count} zonal stats")
        except Exception as e:
            print(f"Problem reading the zonal results table: {e}")
            okay = False
            return okay

        print("Joining zonal stats back to Object ID")

        try:
            with arcpy.da.UpdateCursor(self.feature_class, ["OBJECTID", output_field]) as cursor:
                for row in cursor:
                    object_id = row[0]
                    if object_id in zonal_results:
                        row[1] = zonal_results[object_id]
                        cursor.updateRow(row)
        except Exception as e:
            print(f"Problem updating feature class: {e}")
            okay = False
            return okay

        arcpy.management.Delete(temp_table)

        print(f"Zonal stats '{statistic_type}' added to field '{output_field}'.")
        return okay

    def save_as(self, output_path):
        arcpy.management.CopyFeatures(self.feature_class, output_path)
        print(f"Saved to {output_path}")

    def extract_to_pandas_df(self, fields=None):
        okay = True

        if fields is None:
            fields = [f.name for f in arcpy.ListFields(self.feature_class) if f.type not in ('Geometry', 'OID')]
        else:
            true_fields = [f.name for f in arcpy.ListFields(self.feature_class) if f.type not in ('Geometry', 'OID')]
            disallowed = [user_f for user_f in fields if user_f not in true_fields]

            if len(disallowed) != 0:
                print("Fields given by user are not valid for this table")
                print(disallowed)
                okay = False
                return okay, None

        try:
            with arcpy.da.SearchCursor(self.feature_class, fields) as cursor:
                rows = [row for row in cursor]
        except Exception as e:
            print(f"Problem extracting rows: {e}")
            okay = False
            return okay, None

        df = pd.DataFrame(rows, columns=fields)

        return okay, df


class smartPanda(pd.DataFrame):

    @property
    def _constructor(self):
        return smartPanda

    def scatterplot(self, x_field, y_field, title=None,
                    x_min=None, x_max=None,
                    y_min=None, y_max=None):

        for field in [x_field, y_field]:
            if field not in self.columns:
                raise ValueError(f"Field '{field}' not found in DataFrame columns.")

        df_to_plot = self
        if x_min is not None:
            df_to_plot = df_to_plot[df_to_plot[x_field] >= x_min]
        if x_max is not None:
            df_to_plot = df_to_plot[df_to_plot[x_field] <= x_max]
        if y_min is not None:
            df_to_plot = df_to_plot[df_to_plot[y_field] >= y_min]
        if y_max is not None:
            df_to_plot = df_to_plot[df_to_plot[y_field] <= y_max]

        plt.figure(figsize=(8, 6))
        plt.scatter(df_to_plot[x_field], df_to_plot[y_field])
        plt.xlabel(x_field)
        plt.ylabel(y_field)
        plt.title(title if title else f"{y_field} vs {x_field}")
        plt.grid(True)
        plt.show()

    def mean_field(self, field):
        return self[field].mean(skipna=True)

    def save_scatterplot(self, x_field, y_field, outfile, title=None,
                         x_min=None, x_max=None,
                         y_min=None, y_max=None):

        for field in [x_field, y_field]:
            if field not in self.columns:
                raise ValueError(f"Field '{field}' not found in DataFrame columns.")

        df_to_plot = self
        if x_min is not None:
            df_to_plot = df_to_plot[df_to_plot[x_field] >= x_min]
        if x_max is not None:
            df_to_plot = df_to_plot[df_to_plot[x_field] <= x_max]
        if y_min is not None:
            df_to_plot = df_to_plot[df_to_plot[y_field] >= y_min]
        if y_max is not None:
            df_to_plot = df_to_plot[df_to_plot[y_field] <= y_max]

        plt.figure(figsize=(8, 6))
        plt.scatter(df_to_plot[x_field], df_to_plot[y_field])
        plt.xlabel(x_field)
        plt.ylabel(y_field)
        plt.title(title if title else f"{y_field} vs {x_field}")
        plt.grid(True)
        plt.savefig(outfile)
        plt.close()

    def plot_from_file(self, csv_control_file_path):
        try:
            params = pd.read_csv(csv_control_file_path)
        except Exception as e:
            print(f"Problem reading the {csv_control_file_path}: {e}")
            return False

        try:
            param_dict = {k.strip(): v for k, v in zip(params['Param'], params['Value'])}
        except Exception as e:
            print(f"Problem setting up dictionary: {e}")
            return False

        required_params = ["x_field", "y_field", "outfile"]
        missing = [m for m in required_params if m not in param_dict.keys()]
        if missing:
            print("The param file needs to have these additional parameters")
            print(missing)
            return False

        optional_params = ["x_min", "x_max", "y_min", "y_max"]
        for p in optional_params:
            if p not in param_dict.keys():
                param_dict[p] = None
            else:
                try:
                    param_dict[p] = float(param_dict[p])
                except Exception:
                    param_dict[p] = None

        try:
            self.save_scatterplot(
                param_dict['x_field'],
                param_dict['y_field'],
                param_dict['outfile'],
                x_min=param_dict['x_min'],
                x_max=param_dict['x_max'],
                y_min=param_dict['y_min'],
                y_max=param_dict['y_max']
            )
            print(f"wrote {param_dict['outfile']}")
            return True
        except Exception as e:
            print(f"Problem saving the scatterplot: {e}")
            return False
